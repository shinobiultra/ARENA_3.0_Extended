# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Forty tokens, twice", "icon": "1-circle-fill", "subtitle": "(10%)"},
    {"title": "One recurrence, three schedules", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Build the layer, load the weights", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "What does the model use?", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "What ends the memory?", "icon": "5-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(5%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"}
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.4] Mamba-2 and State-Space Duality
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-11.png" width="350">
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
Mamba-2 is a recurrent network. After each token, all it keeps is a state of fixed size. A Transformer keeps every past token and can look back at any of them.

So here is a test that should be easy for one and hard for the other. Take forty tokens at random from the vocabulary, and then the same forty again:

```
 Merkel  tray  oxide  Vor  ...  lattice   Merkel  tray  oxide  ???
```

Nothing about language helps here. The only way to know what follows the second `oxide` is to use the first one. What will `mamba2-130m` do in the second copy? Three things could happen:

1. **It guesses.** A running summary blurs forty unrelated tokens into one vector, and nothing can be read back out.
2. **It copies like a tape.** The state plays everything back after a fixed delay. That works as long as the repeat comes at the right moment.
3. **It copies by looking things up**: it finds the earlier `oxide` and reads what came next. That is what attention does. But this model has no attention, no list of past tokens, and nothing to point at.

You'll find out which one it is, and then look for the mechanism inside the released 130M-parameter model.

What lets us find out is the main theorem of the [Mamba-2 paper](https://arxiv.org/abs/2405.21060) (Dao & Gu, 2024), **state-space duality**:
the layer's recurrence is *also* a masked attention matrix, and you can compute it in whichever form suits you.
The authors used this to make training fast. We'll use it to look inside: the recurrent form is how the model runs, and the matrix form is how you can see, edit and break what it does.

In this section you will:

- test whether a recurrent model can copy, then erase one position inside one layer and follow the effect;
- derive the matrix behind the recurrence, and write the same operator as a recurrence, a matrix and a chunked scan that mixes the two;
- build the Mamba-2 layer and its one-token cache, load the released weights, and draw the matrices of the real layers;
- write a detector for what you see, predict the response to a single write, and then try to break your explanation with knock-outs, a reordered sequence and an edit of the keys;
- separate two explanations of what limits the memory, with an experiment you design first.

This is a long section. If you want to split it, the end of Part 3 is a good place to stop: Parts 1 to 3 build the model, and Parts 4 and 5 take it apart.

**Prerequisites:** [1.1] Transformers from Scratch and [5.3] Mamba from Scratch.

If you've done [1.2] Intro to Mech Interp, you'll recognise Part 4. If you haven't, everything you need is explained here.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Forty tokens, twice

You give the released model a sequence it has never seen, twice in a row, and look at what it predicts. Then you erase one position inside one layer and follow the effect.

> ##### Learning Objectives
>
> - Measure whether a model copies, against a control where there is nothing to copy
> - Use hooks to erase one position's input to one layer, and read the raw result

### 2️⃣ One recurrence, three schedules

You unroll the recurrence by hand, then write it as code in three ways that must agree.

> ##### Learning Objectives
>
> - Derive the matrix form of the state-space recurrence
> - Implement the matrix, the recurrence, and the chunked schedule that Mamba-2 trains with
> - Understand why the decay between two positions must never be computed as a difference of running sums

### 3️⃣ Build the layer, load the weights

You build the full Mamba-2 layer around your scan, run it one token at a time with a cache, load the released weights and check your logits against Transformers. Then you draw the real layers' matrices.

> ##### Learning Objectives
>
> - Implement the Mamba-2 mixer and its one-token cache
> - Verify an implementation against released weights and an independent library
> - Compute the matrix of every head of a real layer

### 4️⃣ What does the model use?

You turn what you saw into a detector, run it on all 24 layers, and then try to prove yourself wrong.

> ##### Learning Objectives
>
> - Write a detector and validate it on a second sequence length
> - Predict a layer's response to one write, and measure it
> - Compare a knock-out with a matched control, layer by layer
> - Build an experiment in which two explanations of the same pattern predict different results

### 5️⃣ What ends the memory?

You put more and more between the two halves, write down two explanations for what you see, and run the experiment that separates them.

> ##### Learning Objectives
>
> - State what each of two rival hypotheses predicts before running anything
> - Implement a two-by-two intervention on the state

### 🎯 Held-out Quiz

Five predictions about runs you haven't seen, scored locally.

### ☆ Bonus

Open questions, what this lesson doesn't show, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on a laptop CPU, in less than ten minutes of computing if you run the whole notebook. You need no GPU, and about 4 GB of memory. The first run downloads the released checkpoint (about 0.5 GB).
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

from __future__ import annotations

MAIN = __name__ == "__main__"

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# FILTERS: ~python
from __future__ import annotations
# END FILTERS

import copy
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

chapter = "chapter5_modern_architectures"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_mamba2_ssd.tests as tests
import part4_mamba2_ssd.utils as utils

if MAIN:
    t.set_num_threads(min(8, t.get_num_threads()))
    _ = t.set_grad_enabled(False)  # nothing is trained in this lesson

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Forty tokens, twice
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We start with the released model as a black box: Transformers' own implementation with the official weights. You'll build your own in Part 3, and check it against this one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

reference_model = utils.load_reference_model()
total = sum(p.numel() for p in reference_model.parameters())
embedding, unembedding = reference_model.backbone.embeddings.weight, reference_model.lm_head.weight
print(f"{total / 1e6:.0f}M numbers in {len(reference_model.backbone.layers)} layers, an embedding and an unembedding")
print(f"the unembedding repeats the embedding: {t.equal(embedding, unembedding)}; counted once, that's {(total - unembedding.numel()) / 1e6:.0f}M parameters")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 - can it copy?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write two functions.

`next_token_log_probs(logits, tokens)` returns, for every position that has a next token, the log-prob the model gave to the token that actually came next. The shape is `[batch, seq - 1]`.

`copy_experiment(logits_fn, period, n_seqs, seed)` builds two batches of `n_seqs` sequences of length `2 * period`:

- `"repeated"`: `period` random tokens, then the same tokens again;
- `"fresh"`: the same first half, then `period` new random tokens.

The second one is your control: it has the same length and the same kind of tokens, but nothing to copy.
Run `logits_fn` on each batch and return a dictionary from the condition's name to another dictionary with `"tokens"` and `"log_probs"`.

Draw the tokens uniformly from 100 to 49,999 (this skips a few special tokens), and use a `t.Generator` seeded with `seed` so that you get the same sequences every time.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def next_token_log_probs(logits: Tensor, tokens: Tensor) -> Tensor:
    """Log-prob of the token that came next, at every position but the last: [batch, seq - 1]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    log_probs = logits[:, :-1].log_softmax(dim=-1)
    return log_probs.gather(-1, tokens[:, 1:, None]).squeeze(-1)
    # END SOLUTION


def copy_experiment(
    logits_fn: Callable[[Tensor], Tensor], period: int, n_seqs: int, seed: int
) -> dict[str, dict[str, Tensor]]:
    """Tokens and next-token log-probs for repeated sequences and for the control with a fresh second half."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    first_half = t.randint(100, 50_000, (n_seqs, period), generator=generator)
    new_half = t.randint(100, 50_000, (n_seqs, period), generator=generator)
    results = {}
    for name, second_half in {"repeated": first_half, "fresh": new_half}.items():
        tokens = t.cat([first_half, second_half], dim=1)
        results[name] = {"tokens": tokens, "log_probs": next_token_log_probs(logits_fn(tokens), tokens)}
    return results
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_next_token_log_probs(next_token_log_probs)
    tests.test_copy_experiment(copy_experiment)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - the test says that my log-probs are wrong</summary>

Check the alignment. The logits at position `i` are the model's guess for the token at position `i + 1`, not for the token it has just read.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now look at one sequence. This is raw output, one dot per token, with no averaging.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PERIOD = 40
reference_logits = lambda tokens: reference_model(tokens).logits
copying = copy_experiment(reference_logits, PERIOD, n_seqs=1, seed=0)
utils.plot_copying({name: run["log_probs"][0] for name, run in copying.items()}, PERIOD)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/copying.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Which of the three outcomes from the introduction can you already rule out, and which two can't you tell apart yet?

<details>
<summary>Answer</summary>

In the first half both curves sit near or below the uniform guess: random tokens can't be predicted. In the second half the control stays down there, and the repeated sequence jumps to almost 0, which means almost certain.
It takes the model two or three tokens of the second copy to notice.

How much better than guessing is that? A model that only knew *which* forty tokens it had seen, but not their order, could do no better than $\log(1/40) = -3.7$ on average. Nearly every dot in the second half is far above that.

So outcome 1 is out. A recurrent network with a fixed-size state holds forty random tokens and reads them back in order.

You can't yet tell 2 from 3. A tape with a delay of forty steps would draw exactly this picture, because we always repeat after forty steps. We'll come back to that in Part 4 with a second period.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 - erase one position and listen

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Somewhere, the state carries the first copy into the second. To see it, we'll disturb one layer at one moment and listen to that same layer afterwards.

Each block of the model computes `hidden + mixer(norm(hidden))`, and the mixer is the only part that mixes positions. Write `poke_layer(model, tokens, layer, source)`:

- run the model twice, once untouched and once with the input of `model.backbone.layers[layer].mixer` set to zero at position `source` (and only there);
- compare the two outputs of **that mixer**, at every position;
- return a tensor of length `seq`: the norm of the change at each position, divided by the untouched output's norm averaged over all positions.

Use a forward pre-hook to edit the input, and a forward hook to record the output. `tokens` has batch size 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def poke_layer(model: nn.Module, tokens: Tensor, layer: int, source: int) -> Tensor:
    """Size of the change in one mixer's output, at every position, when its input at `source` is erased: [seq]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mixer = model.backbone.layers[layer].mixer
    outputs = []

    def record(module, args, output):
        outputs.append(output[0].detach().clone())

    def erase(module, args):
        hidden = args[0].clone()
        hidden[:, source] = 0
        return (hidden, *args[1:])

    recorder = mixer.register_forward_hook(record)
    try:
        model(tokens)
        eraser = mixer.register_forward_pre_hook(erase)
        try:
            model(tokens)
        finally:
            eraser.remove()
    finally:
        recorder.remove()

    untouched, poked = outputs
    return (poked - untouched).norm(dim=-1) / untouched.norm(dim=-1).mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_poke_layer(poke_layer)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - what do the two hooks receive and return?</summary>

`register_forward_pre_hook` calls your function with `(module, args)`, where `args` is a tuple. If the function returns a tuple, that becomes the module's input. `register_forward_hook` calls it with `(module, args, output)`.

Edit a clone of the input, not the tensor itself, and remove both hooks at the end. A hook you forget stays on the model for the rest of the notebook.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we erase position 12 of the repeated sequence, in layer 4 and then in layer 9. The change at position 12 itself will be large, of course.
What will the rest of each curve look like: a smooth fade, a flat line, or something else?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SOURCE = 12
pokes = {
    layer: {name: poke_layer(reference_model, run["tokens"], layer, SOURCE) for name, run in copying.items()}
    for layer in (4, 9)
}
utils.plot_pokes(pokes, SOURCE)
for layer, curves in pokes.items():
    largest = curves["repeated"][SOURCE + 5 :].argmax().item() + SOURCE + 5
    print(f"layer {layer}: change at position {SOURCE} = {curves['repeated'][SOURCE]:.2f}, "
          f"largest change after position {SOURCE + 4} = {curves['repeated'][largest]:.2f} (at position {largest}); "
          f"same position in the control = {curves['fresh'][largest]:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/pokes.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Describe layer 4's curve in one sentence. Then: where was the information about position 12 while the curve was flat?

<details>
<summary>Answer</summary>

There is a spike at position 12, then almost nothing for 38 positions, and then the change comes back at positions 51 and 52, as large as it was at the start (1.45 against 1.25).
In the control, where nothing repeats, the same position moves by only 0.07.
Layer 9 has the first spike and no echo at all.

As for where the information was: the layer's output shows no sign of it for 38 steps, yet it can't have gone away, because it comes back.
The only thing this layer carries from one position to the next, apart from a convolution that reaches three steps, is its state. So the state must hold something that the output doesn't show.
We'll make that precise in Exercise 3.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Try it yourself - another layer, another position

Change `TRY_LAYER` and `TRY_SOURCE` (any position in the first copy). Does the echo move with the source? Do all layers have one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TRY_LAYER, TRY_SOURCE = 10, 25
utils.plot_pokes({TRY_LAYER: {name: poke_layer(reference_model, run["tokens"], TRY_LAYER, TRY_SOURCE) for name, run in copying.items()}}, TRY_SOURCE)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/try_poke.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- `mamba2-130m` copies forty random tokens almost perfectly. The control with a fresh second half shows no such jump.
- Erasing one position inside one layer can change that layer's output about forty tokens later, with almost nothing in between.

That leaves a puzzle. A recurrent state changes at every step and has no addresses. How can something written at position 12 stay silent for so long and then speak at the right moment?
To answer that, we need to know what the layer computes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ One recurrence, three schedules
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How can a write be silent and then loud? Let's look at what one head of a Mamba-2 layer does.

Think of the state as a notebook that every token both writes in and reads from. At step $t$, a head does three things:

1. **Fade.** Everything already in the notebook is multiplied by one number, $a_t$, between 0 and 1. (The papers write it $\bar{A}_t$ and call it the *decay*, or the discretised transition.)
2. **Write.** The token has a value $x_t$ (what to remember) and a key $B_t$ (the page to file it under). It adds $x_t B_t^\top$ to the notebook.
3. **Read.** The token has a query $C_t$ (the page to look at), and reads out whatever is filed there.

$$
h_t = a_t \, h_{t-1} + x_t B_t^\top, \qquad\qquad y_t = h_t \, C_t .
$$

With numbers from the model you just used: $x_t$ is a vector of 64 values, $B_t$ and $C_t$ have 128 entries, and so the state $h_t$ is a $64 \times 128$ matrix. Each layer has 24 heads.
**Every head has its own values and its own fade, but all 24 share the same $B$ and $C$.**
All four of $x_t$, $a_t$, $B_t$ and $C_t$ are computed from the input at step $t$, so the token itself decides how much to fade, what to write and where to look.

Compared with Mamba-1 ([5.3] Mamba from Scratch), the change is the fade: Mamba-1 had a different one for every channel and every state coordinate, and Mamba-2 has a single number per head.
That restriction is what makes everything in this part possible.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 - unroll it (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise, with pen and paper.
> ```

The state starts at zero.

**(a)** Write out $y_0$, $y_1$ and $y_2$ in terms of the inputs $x_0, x_1, x_2$. Then write the general rule: $y_t = \sum_s M_{ts} \, x_s$. What is $M_{ts}$?

**(b)** Suppose the fades are $a = (0.9, \; 0.5, \; 0.25)$ and every $B$ and $C$ is the single number 1. Fill in the $3 \times 3$ matrix $M$. Which of the three fades never appears, and why?

**(c)** Go back to your plot of layer 4. The response to position 12 was close to zero for a long time, and then large. $M_{ts}$ is a product of two factors.
Which of the two can make a response *grow* as $t$ increases, and which one can't?
What does that tell you about whether the information was in the state while the curve was flat?

<details>
<summary>Hint for (a)</summary>

Follow only $x_0$. It is written once, at step 0. What happens to it at step 1, before anything is read? And at step 2?
</details>

<details>
<summary>Answer</summary>

**(a)** $y_0 = (C_0 \cdot B_0)\, x_0$. At step 1 the old content fades once: $y_1 = a_1 (C_1 \cdot B_0)\, x_0 + (C_1 \cdot B_1)\, x_1$. At step 2 it fades again:
$y_2 = a_1 a_2 (C_2 \cdot B_0)\, x_0 + a_2 (C_2 \cdot B_1)\, x_1 + (C_2 \cdot B_2)\, x_2$. In general, for $s \le t$,

$$
M_{ts} \;=\; \underbrace{(C_t \cdot B_s)}_{\text{does the query match the key?}} \;\times\; \underbrace{a_{s+1} a_{s+2} \cdots a_t}_{\text{how much has it faded since?}}
$$

and $M_{ts} = 0$ for $s > t$. This is masked attention with a query, a key and a value, except that a fade takes the place of the softmax. That is state-space duality.

**(b)**

$$
M = \begin{pmatrix} 1 & 0 & 0 \\ 0.5 & 1 & 0 \\ 0.125 & 0.25 & 1 \end{pmatrix}
$$

$a_0 = 0.9$ never appears: it fades what was in the state *before* the first write, and there was nothing. In general a token's own fade is applied before it writes, so it never touches its own value.
Mixing this up is the most common bug in this lesson.

**(c)** Only the match $C_t \cdot B_s$ can grow. The fade is a product of numbers of at most 1, so with every step it gets smaller or stays the same.
If the response is large at position 51, then the fade up to 51 can't have been close to zero, and the fade up to 30 was at least as large. So the value of position 12 was sitting in the state the whole time.
The tokens in between just weren't looking at that page.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 - the fades, in logs

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Products of many small numbers underflow, so the model works with $\log a_t$ (always at most 0). Write `segment_sums(log_decay)`. For an input of shape `[..., seq]` it returns `[..., seq, seq]`, where entry `[t, s]` is

- the sum of `log_decay` over the steps **after** `s`, up to and including `t`, if `s <= t`. On the diagonal that is an empty sum;
- `-inf` if `s > t`, so that the exponential gives exactly 0.

There is a tempting one-liner: take running totals and subtract two of them.
**Don't.** If one step has a huge fade (the state is wiped) and the next step has a small one, the difference of two huge numbers loses the small one completely. The test checks this.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def segment_sums(log_decay: Tensor) -> Tensor:
    """Entry [t, s] is the sum of log_decay over steps s+1 to t; -inf above the diagonal. [..., seq] -> [..., seq, seq]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    seq = log_decay.shape[-1]
    after_source = t.ones(seq, seq, dtype=t.bool, device=log_decay.device).tril(-1)  # [step, s]: is this step after s?
    steps = log_decay[..., :, None].expand(*log_decay.shape, seq).masked_fill(~after_source, 0.0)
    future = t.ones(seq, seq, dtype=t.bool, device=log_decay.device).triu(1)
    return steps.cumsum(dim=-2).masked_fill(future, -t.inf)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_segment_sums(segment_sums)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Give every column `s` its own private copy of the log-decays, in which the steps that shouldn't count for that `s` have been replaced by something harmless.
Then one running total down each column is enough, and nothing is ever subtracted.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 - the matrix

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Turn your answer to Exercise 3(a) into code. `ssd_matrix(log_decay, B, C)` takes

- `log_decay`: `[batch, seq, heads]`, one fade per step and head;
- `B` and `C`: `[batch, seq, state]`, shared by all heads;

and returns the matrices `M`, with shape `[batch, heads, seq, seq]` (reading position first, then written position).

Then `ssd_quadratic(X, log_decay, B, C)` applies them to the values `X`, of shape `[batch, seq, heads, head_dim]`, and returns outputs of the same shape.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ssd_matrix(log_decay: Tensor, B: Tensor, C: Tensor) -> Tensor:
    """The matrix of every head: [batch, heads, reading position, written position]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    fade = segment_sums(log_decay.transpose(1, 2)).exp()
    match = t.einsum("btn,bsn->bts", C, B)
    return fade * match[:, None]
    # END SOLUTION


def ssd_quadratic(X: Tensor, log_decay: Tensor, B: Tensor, C: Tensor) -> Tensor:
    """Apply every head's matrix to that head's values: [batch, seq, heads, head_dim]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return t.einsum("bhts,bshp->bthp", ssd_matrix(log_decay, B, C), X)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ssd_matrix(ssd_matrix)
    tests.test_ssd_quadratic(ssd_quadratic)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Check it against what you worked out by hand in Exercise 3(b):
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

one = t.ones(1, 3, 1)
print(ssd_matrix(t.tensor([0.9, 0.5, 0.25]).log().reshape(1, 3, 1), one, one)[0, 0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">tensor([[1.0000, 0.0000, 0.0000],
        [0.5000, 1.0000, 0.0000],
        [0.1250, 0.2500, 1.0000]])</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 - the recurrence

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

The matrix has `seq * seq` entries per head. The recurrence needs none of them. Write `ssd_recurrent(X, log_decay, B, C, initial_state=None)` as a loop over positions: fade, write, read.
The state has shape `[batch, heads, head_dim, state]` and starts at zero unless `initial_state` is given.

Return the outputs, `[batch, seq, heads, head_dim]`, and the state after the last position.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ssd_recurrent(
    X: Tensor, log_decay: Tensor, B: Tensor, C: Tensor, initial_state: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """The same operator, one position at a time. Returns the outputs and the final state."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch, seq, heads, head_dim = X.shape
    state = X.new_zeros(batch, heads, head_dim, B.shape[-1]) if initial_state is None else initial_state
    outputs = []
    for position in range(seq):
        fade = log_decay[:, position].exp()[..., None, None]
        write = t.einsum("bhp,bn->bhpn", X[:, position], B[:, position])
        state = fade * state + write
        outputs.append(t.einsum("bhpn,bn->bhp", state, C[:, position]))
    return t.stack(outputs, dim=1), state
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ssd_recurrent(ssd_recurrent)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 - chunks

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-40 minutes on this exercise.
> ```

The recurrence is cheap, but your loop handles one position after another. The matrix is one big parallel product, but it grows with the square of the length.
([5.3] made a recurrence parallel with an associative scan. This is a different way out, and it uses the matrix you just wrote.)
Mamba-2 trains with a mix of the two: cut the sequence into chunks, use the matrix *inside* each chunk, and carry a state only *between* chunks.

Take a chunk of `Q` positions, with some state arriving from the chunk before it. Every output in the chunk has two sources:

- **Written inside the chunk.** That's your matrix, but only a `Q x Q` one.
- **Written before the chunk.** All of that is in the arriving state. It has to fade from the chunk's start to the reading position, and then be read with that position's `C`.

And to hand a state on to the next chunk, the arriving state fades through the whole chunk, and everything written inside is added, each value faded from its own position to the chunk's end.

`ssd_chunked` has the same arguments and return values as `ssd_recurrent`, plus two:

- `chunk_size`. If it doesn't divide the length, pad the end. Think about which `log_decay` a padded step needs so that the final state is still right.
- `cut_chunks`: the indices of the chunks whose arriving state is **erased**. We'll use it in Part 4 to take the memory away at a place we choose.

The only Python loop should be over chunks. Use `segment_sums` wherever you need a fade between two positions in a chunk.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ssd_chunked(
    X: Tensor,
    log_decay: Tensor,
    B: Tensor,
    C: Tensor,
    chunk_size: int,
    initial_state: Tensor | None = None,
    cut_chunks: Sequence[int] = (),
) -> tuple[Tensor, Tensor]:
    """The same operator again: a matrix inside each chunk, a recurrence between chunks."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch, seq, heads, head_dim = X.shape
    pad = -seq % chunk_size
    X = F.pad(X, (0, 0, 0, 0, 0, pad)).unflatten(1, (-1, chunk_size))  # [batch, chunk, q, head, p]
    log_decay = F.pad(log_decay, (0, 0, 0, pad)).unflatten(1, (-1, chunk_size)).permute(0, 3, 1, 2)  # [batch, head, chunk, q]
    B = F.pad(B, (0, 0, 0, pad)).unflatten(1, (-1, chunk_size))  # [batch, chunk, q, state]
    C = F.pad(C, (0, 0, 0, pad)).unflatten(1, (-1, chunk_size))

    # Written inside the chunk: a small matrix per chunk
    fade_inside = segment_sums(log_decay).exp()  # [batch, head, chunk, q, k]
    match = t.einsum("bcqn,bckn->bcqk", C, B)
    outputs = t.einsum("bhcqk,bckhp->bcqhp", fade_inside * match[:, None], X)
    # What each chunk adds to the state it hands on: its values, faded to its last position
    writes = t.einsum("bhck,bckhp,bckn->bchpn", fade_inside[..., -1, :], X, B)
    # The fade of the arriving state, from the chunk's start through each position
    fade_arriving = log_decay.cumsum(dim=-1).exp()

    state = X.new_zeros(batch, heads, head_dim, B.shape[-1]) if initial_state is None else initial_state
    carried = []
    for chunk in range(X.shape[1]):
        if chunk in cut_chunks:
            state = t.zeros_like(state)
        carried.append(t.einsum("bqn,bhpn,bhq->bqhp", C[:, chunk], state, fade_arriving[:, :, chunk]))
        state = fade_arriving[:, :, chunk, -1, None, None] * state + writes[:, chunk]
    outputs = outputs + t.stack(carried, dim=1)
    return outputs.flatten(1, 2)[:, :seq], state
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ssd_chunked(ssd_chunked)
    tests.test_cut_chunks(ssd_chunked)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - what the test's message about the final state usually means</summary>

There are two different fades to the edge of a chunk, and they're easy to swap. The arriving state fades through *every* step of the chunk, including the first.
A value written at step `k` of the chunk fades only through the steps *after* `k`.
</details>

<details>
<summary>Help - my outputs are right but the test on wiped states fails</summary>

You computed a fade as the difference between two running totals somewhere, probably from step `k` to the end of the chunk. You already have that fade: look at the last row of the matrix you built for the inside of the chunk.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
All three schedules compute the same thing, so the only difference is speed. To see it, note what the two extremes are. With chunks of size 1 the matrix part is trivial and you have a recurrence.
With one chunk as long as the sequence there is no recurrence left, and you have the full matrix. The chunk size is a dial that turns a recurrent network into attention.

**Make a prediction first:** we time a sequence of length 2,048 for chunk sizes from 1 to 2,048. Where on the dial is the fastest point: at one of the ends, or somewhere in between?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def random_ssd_inputs(seq: int, heads: int = 8, head_dim: int = 32, state: int = 64, seed: int = 0) -> tuple[Tensor, ...]:
    """Random X, log_decay, B and C for one sequence, in float32."""
    generator = t.Generator().manual_seed(seed)
    X = t.randn(1, seq, heads, head_dim, generator=generator)
    log_decay = -0.3 * t.rand(1, seq, heads, generator=generator)
    B, C = t.randn(2, 1, seq, state, generator=generator)
    return X, log_decay, B, C


def cpu_ms(function: Callable, *args) -> float:
    """CPU time of the cheapest of five calls, in milliseconds, summed over threads. Unlike wall time, it hardly depends on
    what else the machine is doing."""
    times = []
    for _ in range(5):
        start = time.process_time()
        function(*args)
        times.append(1000 * (time.process_time() - start))
    return min(times)


speed_inputs = random_ssd_inputs(2048)
recurrent_output, _ = ssd_recurrent(*speed_inputs)
chunk_sizes = [1, 4, 16, 64, 256, 2048]
chunked_ms = [cpu_ms(ssd_chunked, *speed_inputs, size) for size in chunk_sizes]
recurrent_ms, matrix_ms = cpu_ms(ssd_recurrent, *speed_inputs), cpu_ms(ssd_quadratic, *speed_inputs)
utils.plot_chunk_times(chunk_sizes, chunked_ms, recurrent_ms, matrix_ms)
print("CPU milliseconds: " + ", ".join(f"chunk {size}: {ms:.0f}" for size, ms in zip(chunk_sizes, chunked_ms)) + f"; recurrence: {recurrent_ms:.0f}; matrix: {matrix_ms:.0f}")
largest_error = max((ssd_chunked(*speed_inputs, size)[0] - recurrent_output).abs().max().item() for size in chunk_sizes)
print(f"largest difference between any chunk size and the recurrence: {largest_error:.1e} (outputs are of size {recurrent_output.abs().max():.0f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/chunk_times.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - why is neither end of the dial the fastest?**

<details>
<summary>Answer</summary>

Small chunks mean many trips through the Python loop, and each trip does very little work. Large chunks mean a big matrix: with chunk size $Q$ the matrices have $L \times Q$ entries in total, so the work grows with $Q$.
In between, a few dozen loop steps each do a well-sized piece of matrix work. On our machine the best size was 64, at 23 ms, against 269 ms for the plain recurrence and 844 ms for the full matrix.

Your numbers will differ, and so may the best size. These timings say nothing about training on a GPU, where the loop is compiled too.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- One head's output is $y = Mx$ with $M_{ts} = (C_t \cdot B_s) \times$ (the fade between $s$ and $t$). It is attention without a softmax.
- The fade can only shrink with distance. So a response that comes *back* after a silence must come from the match between a query and a key.
- Recurrence, matrix and chunks are three schedules for the same operator. The chunk size interpolates between the first two.

So the formula *allows* silence followed by a loud answer. Does the real layer do it that way? For that we need the real $B$, $C$ and fades.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Build the layer, load the weights
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Can a real layer keep a value silent and then bring it back? To look, we need its real $B$, $C$ and fades. So in this part you build the layer that computes them, load the released weights into it, and draw its matrices.

The scan needs values, fades, keys and queries. The rest of the layer is what produces them from the input, and what turns the scan's output back into something to add to the residual stream.

1. One linear map takes the 768-dimensional input to `gate` (1,536 numbers), `xBC` (1,536 for the values, then 128 for `B`, then 128 for `C`) and one raw step size per head (24).
2. `xBC` goes through a short **causal convolution**: each of its 1,792 channels becomes a weighted sum of its own current and last three values, with weights of its own. Then a SiLU.
   Keep this step in mind. It is the only place, other than the state, where a position sees its neighbours.
3. The step size is $\Delta = \text{softplus}(\text{raw} + \text{bias})$, one positive number per position and head. It does two jobs:
   $\log a_t = -A \Delta_t$, where $A > 0$ is one learned number per head, and the value that gets written is $\Delta_t x_t$.
   So a token with a small $\Delta$ hardly fades the state and hardly writes to it.
4. After the scan: add a skip connection $D x$ (one learned $D$ per head), multiply by SiLU(`gate`), apply an RMS norm, and project back to 768.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass(frozen=True)
class Mamba2Config:
    """Sizes of `mamba2-130m`."""

    vocab_size: int = 50288
    d_model: int = 768
    n_layers: int = 24
    d_inner: int = 1536
    n_heads: int = 24
    head_dim: int = 64
    d_state: int = 128
    d_conv: int = 4
    chunk_size: int = 32
    eps: float = 1e-5


@dataclass
class ScanInputs:
    """Everything one layer computes from its input before the scan."""

    gate: Tensor  # [batch, seq, d_inner]
    X: Tensor  # [batch, seq, heads, head_dim], the values after the convolution
    dt: Tensor  # [batch, seq, heads], the step size
    log_decay: Tensor  # [batch, seq, heads], -A * dt
    B: Tensor  # [batch, seq, d_state], the keys
    C: Tensor  # [batch, seq, d_state], the queries

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 - the mixer

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-40 minutes on this exercise.
> ```

The parameters are given, with the names of the released checkpoint. Fill in the two methods around the scan:

- `scan_inputs(hidden)` does steps 1 to 3 and returns a `ScanInputs`. `A_log` holds $\log A$. The convolution must be causal: position `t` sees positions `t - 3` to `t`, and positions before the start count as zero.
- `read_out(Y, inputs)` does step 4, from the scan's output `Y` of shape `[batch, seq, heads, head_dim]` to `[batch, seq, d_model]`.

`forward` is given. It runs your chunked scan in between. It also has two openings we'll use in Part 4:
`edit_inputs` may replace the `ScanInputs` before the scan, and `edit_matrix` may replace the matrices, in which case the layer runs in matrix form.
Editing one entry of an attention pattern is easy in the matrix form and has no simple counterpart in the recurrence. That's the practical value of having both.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class Mamba2Mixer(nn.Module):
    """One Mamba-2 layer without its norm and residual connection. Parameter names match the released checkpoint."""

    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.config = config
        self.xBC_size = config.d_inner + 2 * config.d_state
        self.in_proj = nn.Linear(config.d_model, config.d_inner + self.xBC_size + config.n_heads, bias=False)
        self.conv1d = nn.Conv1d(self.xBC_size, self.xBC_size, config.d_conv, groups=self.xBC_size)
        self.dt_bias = nn.Parameter(t.zeros(config.n_heads))
        self.A_log = nn.Parameter(t.zeros(config.n_heads))
        self.D = nn.Parameter(t.ones(config.n_heads))
        self.norm = nn.RMSNorm(config.d_inner, eps=config.eps)
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)

    def scan_inputs(self, hidden: Tensor) -> ScanInputs:
        """From the layer's (normalised) input, [batch, seq, d_model], to everything the scan needs."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        config = self.config
        gate, xBC, raw_dt = self.in_proj(hidden).split([config.d_inner, self.xBC_size, config.n_heads], dim=-1)
        padded = F.pad(xBC.transpose(1, 2), (config.d_conv - 1, 0))
        xBC = F.silu(self.conv1d(padded)).transpose(1, 2)
        X, B, C = xBC.split([config.d_inner, config.d_state, config.d_state], dim=-1)
        dt = F.softplus(raw_dt + self.dt_bias)
        return ScanInputs(
            gate=gate,
            X=X.unflatten(-1, (config.n_heads, config.head_dim)),
            dt=dt,
            log_decay=-self.A_log.exp() * dt,
            B=B,
            C=C,
        )
        # END SOLUTION

    def read_out(self, Y: Tensor, inputs: ScanInputs) -> Tensor:
        """From the scan's output, [batch, seq, heads, head_dim], to the layer's output, [batch, seq, d_model]."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        Y = (Y + self.D[:, None] * inputs.X).flatten(2)
        return self.out_proj(self.norm(Y * F.silu(inputs.gate)))
        # END SOLUTION

    def forward(
        self,
        hidden: Tensor,
        edit_inputs: Callable[[ScanInputs], ScanInputs] | None = None,
        edit_matrix: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        inputs = self.scan_inputs(hidden)
        if edit_inputs is not None:
            inputs = edit_inputs(inputs)
        if edit_matrix is None:
            written = inputs.X * inputs.dt[..., None]
            Y, _ = ssd_chunked(written, inputs.log_decay, inputs.B, inputs.C, self.config.chunk_size)
        else:  # the same operator as one matrix per head; you'll write `layer_matrices` in Exercise 10
            Y = t.einsum("bhts,bshp->bthp", edit_matrix(layer_matrices(inputs)), inputs.X)
        return self.read_out(Y, inputs)


# HIDE
if MAIN:
    tests.test_mixer_by_hand(Mamba2Mixer, Mamba2Config)
    tests.test_mixer_is_causal(Mamba2Mixer, Mamba2Config)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - my convolution sees the future, or returns a sequence that is too long</summary>

`nn.Conv1d` wants `[batch, channels, seq]`, so transpose before and after. Pad three zeros on the left only. If you pad both sides, the output is longer than the input and every position sees tokens that come after it.
</details>

<details>
<summary>Help - the shapes work, but the hand-computed test fails</summary>

Check the order in `read_out`: the gate comes *before* the norm. Then check that you return the plain `X`, without the factor `dt`. `forward` multiplies by `dt` itself, and the skip connection needs the plain values.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The rest of the model is a stack of `hidden + mixer(norm(hidden))` blocks between an embedding and an unembedding. It's given below.
`edit_inputs` and `edit_matrix` are now dictionaries from a layer's index to the edit for that layer, and `run_from` starts in the middle of the model, so that editing layer 20 doesn't mean running layers 0 to 19 again.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class Mamba2Block(nn.Module):
    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.norm = nn.RMSNorm(config.d_model, eps=config.eps)
        self.mixer = Mamba2Mixer(config)

    def forward(self, hidden: Tensor, **edits) -> Tensor:
        return hidden + self.mixer(self.norm(hidden), **edits)


class Mamba2Backbone(nn.Module):
    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([Mamba2Block(config) for _ in range(config.n_layers)])
        self.norm_f = nn.RMSNorm(config.d_model, eps=config.eps)


class Mamba2LM(nn.Module):
    """The full language model, with openings to edit any layer's scan inputs or matrices."""

    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.config = config
        self.backbone = Mamba2Backbone(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def run_from(self, hidden: Tensor, first_layer: int, edit_inputs: dict | None = None, edit_matrix: dict | None = None) -> Tensor:
        """Logits, starting from the residual stream just before `first_layer`."""
        for index in range(first_layer, self.config.n_layers):
            hidden = self.backbone.layers[index](
                hidden, edit_inputs=(edit_inputs or {}).get(index), edit_matrix=(edit_matrix or {}).get(index)
            )
        return self.lm_head(self.backbone.norm_f(hidden))

    def forward(self, tokens: Tensor, edit_inputs: dict | None = None, edit_matrix: dict | None = None) -> Tensor:
        return self.run_from(self.backbone.embeddings(tokens), 0, edit_inputs, edit_matrix)

    def residuals(self, tokens: Tensor) -> list[Tensor]:
        """The residual stream just before every layer."""
        hidden = [self.backbone.embeddings(tokens)]
        for block in self.backbone.layers[:-1]:
            hidden.append(block(hidden[-1]))
        return hidden

    def scan_inputs(self, tokens: Tensor, layer: int) -> ScanInputs:
        """What `layer`'s scan sees when the model reads `tokens`."""
        block = self.backbone.layers[layer]
        return block.mixer.scan_inputs(block.norm(self.residuals(tokens)[layer]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 - one token at a time

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

When a recurrent model generates text, it reads one token and forgets the input. What it must keep per layer is small and doesn't grow: the state, and the last three inputs of the convolution.

Write `mixer_step(mixer, hidden, cache)`. `hidden` is the layer's input for one position, `[batch, d_model]`. The cache holds

- `conv`: `[batch, d_conv - 1, xBC_size]`, the raw `xBC` (before convolution and SiLU) of the last three positions, oldest first;
- `state`: `[batch, heads, head_dim, d_state]`.

Return the layer's output for this position, `[batch, d_model]`, and a new cache. Running it over a sequence must give the same outputs as `mixer(hidden)`.
You may use `mixer.read_out`, but not `mixer.scan_inputs`, which needs the whole sequence.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass
class MixerCache:
    conv: Tensor  # [batch, d_conv - 1, xBC_size]
    state: Tensor  # [batch, heads, head_dim, d_state]


def empty_cache(mixer: Mamba2Mixer, batch: int) -> MixerCache:
    """The cache before the first token: zeros."""
    config = mixer.config
    return MixerCache(
        conv=t.zeros(batch, config.d_conv - 1, mixer.xBC_size),
        state=t.zeros(batch, config.n_heads, config.head_dim, config.d_state),
    )


def mixer_step(mixer: Mamba2Mixer, hidden: Tensor, cache: MixerCache) -> tuple[Tensor, MixerCache]:
    """One position through one layer, using only the cache for everything that came before."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    config = mixer.config
    gate, xBC, raw_dt = mixer.in_proj(hidden).split([config.d_inner, mixer.xBC_size, config.n_heads], dim=-1)
    window = t.cat([cache.conv, xBC[:, None]], dim=1)  # [batch, d_conv, xBC_size], oldest first
    xBC = F.silu(t.einsum("bkc,ck->bc", window, mixer.conv1d.weight[:, 0]) + mixer.conv1d.bias)
    X, B, C = xBC.split([config.d_inner, config.d_state, config.d_state], dim=-1)
    X = X.unflatten(-1, (config.n_heads, config.head_dim))
    dt = F.softplus(raw_dt + mixer.dt_bias)
    log_decay = -mixer.A_log.exp() * dt

    state = log_decay.exp()[..., None, None] * cache.state + t.einsum("bhp,bn->bhpn", X * dt[..., None], B)
    Y = t.einsum("bhpn,bn->bhp", state, C)
    inputs = ScanInputs(gate[:, None], X[:, None], dt[:, None], log_decay[:, None], B[:, None], C[:, None])
    return mixer.read_out(Y[:, None], inputs)[:, 0], MixerCache(conv=window[:, 1:], state=state)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mixer_step(mixer_step, Mamba2Mixer, Mamba2Config, MixerCache)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - the first few positions match and then the outputs drift apart</summary>

Look at the order in which the cache is updated. The current token belongs in the convolution's window *before* you use it, and the new cache keeps the most recent three entries of that window.
If you store the values after the convolution or after the SiLU, position 0 is right and everything after it is wrong.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now load the released weights into your model, and compare it with Transformers' on the sequence from Part 1. Then run your model once more, one token at a time.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

with t.device("meta"):
    model = Mamba2LM(Mamba2Config())
model.load_state_dict(utils.load_released_state_dict(), strict=True, assign=True)
model.requires_grad_(False).eval()

tokens = copying["repeated"]["tokens"]
logits, reference_result = model(tokens), reference_logits(tokens)
print(f"largest logit difference to Transformers: {(logits - reference_result).abs().max():.1e} (logits reach {logits.abs().max():.0f})")
print(f"same top token at {(logits.argmax(-1) == reference_result.argmax(-1)).float().mean():.0%} of positions")


def run_one_by_one(model: Mamba2LM, tokens: Tensor) -> tuple[Tensor, list[MixerCache]]:
    """Logits from reading `tokens` one at a time, and the caches after the last one."""
    caches = [empty_cache(block.mixer, len(tokens)) for block in model.backbone.layers]
    logits = []
    for token in tokens.T:
        hidden = model.backbone.embeddings(token)
        for index, block in enumerate(model.backbone.layers):
            output, caches[index] = mixer_step(block.mixer, block.norm(hidden), caches[index])
            hidden = hidden + output
        logits.append(model.lm_head(model.backbone.norm_f(hidden)))
    return t.stack(logits, dim=1), caches


step_logits, caches = run_one_by_one(model, tokens)
size = sum(cache.conv.numel() + cache.state.numel() for cache in caches)
print(f"largest logit difference, one token at a time: {(step_logits - logits).abs().max():.1e}")
print(f"everything the model remembers after {tokens.shape[1]} tokens: {size / 1e6:.1f}M numbers, and the same after a million tokens")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (small differences in the last digits are fine)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Downloading bytes:           |  0.00B            
Reconstructing (incomplete total...): |          |  0.00B /  0.00B            
largest logit difference to Transformers: 1.3e-04 (logits reach 169)
same top token at 100% of positions
largest logit difference, one token at a time: 5.8e-04
everything the model remembers after 80 tokens: 4.8M numbers, and the same after a million tokens</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Your model is the released model. From here on we use yours, because you can open it up.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 10 - the matrices of a real layer

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `layer_matrices(inputs)`. From one layer's `ScanInputs` it returns `[batch, heads, seq, seq]`, such that head `h`'s matrix applied to `inputs.X[:, :, h]` gives exactly what the scan inside `forward` outputs for that head.

Look at how `forward` calls the scan before you write it. `ssd_matrix` alone is not quite it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def layer_matrices(inputs: ScanInputs) -> Tensor:
    """The matrix from a layer's values X (not dt * X) to its scan output, for every head: [batch, heads, seq, seq]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return ssd_matrix(inputs.log_decay, inputs.B, inputs.C) * inputs.dt.transpose(1, 2)[:, :, None, :]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_layer_matrices(layer_matrices, ScanInputs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The scan is fed `dt * X`. That scales each *written* position. Which axis of the matrix is that?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** in Part 1, erasing position 12 of layer 4's input changed its output about forty positions later. We now draw $|M|$ for a few heads of layers 4 and 9, on the same eighty tokens.
Sketch what you expect layer 4's matrix to look like, and layer 9's.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SHOWN = [(4, 19), (4, 0), (4, 8), (9, 0)]
layer_inputs = {layer: model.scan_inputs(tokens, layer) for layer in (4, 9)}
utils.plot_matrices({f"layer {layer}, head {head}": layer_matrices(layer_inputs[layer])[0, head] for layer, head in SHOWN})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/real_matrices.png" width="1200">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Compare the layer 4 heads with each other, and then with layer 9. How far from the main diagonal is the thing you see? Count carefully: is it 39, 40 or 41?

<details>
<summary>Answer</summary>

Heads 19 and 0 of layer 4 have a second, thin diagonal. It begins where the second copy begins, and it is **39** positions back: reader 40 looks at position 1, reader 51 at position 12.

Head 8 sits in the same layer and has the same queries and keys, so its match has the same diagonal. But its state fades within about one token, and there is nothing left to match.
Layer 9, head 0 looks at its recent past only. That's the flat curve you saw in Part 1.

If 39 surprises you because the biggest echo in Part 1 was at position 52, forty steps after the erased one: there we erased the layer's whole input at position 12.
Through the convolution, that input also shapes the *key* of position 13, which is the key that reader 52 looks for.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Your Mamba-2 reproduces the released model's logits, in chunks and one token at a time.
- Written as a matrix, a real recurrent layer has an attention pattern you can look at.
- On a repeated sequence, layer 4's pattern has a second diagonal, 39 positions back.

A pattern in a heatmap is only a suggestion, though. Is it in other layers too? Does the model need it? And could it be a tape with a fixed delay after all?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ What does the model use?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You've seen one layer on one sequence. Now we make it a measurement, and then we try to break the explanation.

There are two ways to describe the second diagonal, and so far they fit equally well:

- **Position.** "Look one period back, minus one."
- **Content.** "Find the earlier copy of the token I've just read, and look at what followed it." In Transformers, a head that does this is called an *induction head*, and the diagonal is its *induction stripe*.

A reader at position $t$ in the second copy looks 39 positions back, and the earlier copy of its token stands 40 back. So both descriptions point at the same entry. We'll need an experiment in which they don't.

The fade can't produce a diagonal (Exercise 3c), so if this is real it must be in the match $C_t \cdot B_s$. That's good news for a detector: the match is shared by all 24 heads, so there is only one matrix per layer to check.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 11 - a detector

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write `offset_scores(match, period, offsets)`. `match` holds $C_t \cdot B_s$ for a batch of repeated sequences, `[batch, seq, seq]`, with the reading position $t$ first. Only use

- readers in the second copy, from position `period + 5` on;
- written positions in the first copy, `s < period`, as the background.

For each offset, take the mean of `match` over all entries exactly `offset` positions back from a reader. Subtract the mean of the background and divide by the background's standard deviation. Return one score per offset.

So a score of 0 means "nothing special about looking this far back", and 5 means that the average entry on this diagonal is five standard deviations above a typical entry.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def offset_scores(match: Tensor, period: int, offsets: Sequence[int]) -> Tensor:
    """How far the mean match at each offset stands out from the first copy's background, in standard deviations."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    readers = t.arange(period + 5, 2 * period)
    background = match[:, readers, :period]
    on_offset = t.stack([match[:, readers, readers - offset].mean() for offset in offsets])
    return (on_offset - background.mean()) / background.std()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_offset_scores(offset_scores)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We run it on every layer, for seven offsets around one period. There are three panels: a period of 40, a period of 25, and the control with a fresh second half.

The second period is there for the tape. If the model played its input back after a fixed delay, the delay would not move when the period does.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def all_offset_scores(run: dict[str, Tensor], period: int, offsets: Sequence[int]) -> Tensor:
    """`offset_scores` for every layer: [layers, offsets]."""
    rows = []
    for block, hidden in zip(model.backbone.layers, model.residuals(run["tokens"])):
        inputs = block.mixer.scan_inputs(block.norm(hidden))
        rows.append(offset_scores(t.einsum("btn,bsn->bts", inputs.C, inputs.B), period, offsets))
    return t.stack(rows)


my_logits = lambda batch: model(batch)
search_40, search_25 = (copy_experiment(my_logits, period, n_seqs=4, seed=1) for period in (40, 25))
offsets_40, offsets_25 = range(36, 43), range(21, 28)
panels = {
    "period 40": all_offset_scores(search_40["repeated"], 40, offsets_40),
    "period 25": all_offset_scores(search_25["repeated"], 25, offsets_25),
    "control: fresh second half": all_offset_scores(search_40["fresh"], 40, offsets_40),
}
utils.plot_offset_scores(panels, dict(zip(panels, (offsets_40, offsets_25, offsets_40))))
print("layer:       " + "".join(f"{layer:>5d}" for layer in range(24)))
print("39 of 40:    " + "".join(f"{score:5.1f}" for score in panels["period 40"][:, 3]))
print("24 of 25:    " + "".join(f"{score:5.1f}" for score in panels["period 25"][:, 3]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/offset_scores.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Look at which column lights up in each panel, and at which layers. Is the tape still possible?

<details>
<summary>Answer</summary>

With a period of 40, one column lights up: 39 back. With a period of 25 the same layers light up, but now 24 back. In the control nothing does.
So the diagonal follows the repeat, and a tape with one fixed delay is ruled out as an explanation of it. "Look one period back, minus one" is still possible, if the model can work out the period.

The layers are 2, 4, 6, 10, 14, 16 and 19. Layer 13 is close to the threshold, and its score is spread over neighbouring offsets.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MATCHING = [layer for layer in range(24) if min(panels["period 40"][layer, 3], panels["period 25"][layer, 3]) > 2.5]
OTHERS = [layer for layer in range(24) if layer not in MATCHING]
print("layers above 2.5 at both periods:", MATCHING)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Summary statistics can fool you, so compare them with the pictures you drew in Part 3: layer 4 has the diagonal and a high score, layer 9 has neither. We fixed this list of layers on eight sequences.
Everything below uses new ones.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 12 - predict the echo

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

In Part 1 you measured an echo (an *impulse response*, in the language of signal processing) without knowing where it came from. Now you have a formula, so you should be able to *predict* one.

We nudge the value $x_s$ of one head at one position and leave $B$, $C$ and every step size exactly as they are. The formula says that head's output at position $t$ changes by $M_{ts}$ times the nudge.
So the whole response, with its sign, is column $s$ of the matrix.

Write `impulse_response(inputs, head, source, chunk_size)`. `inputs` is a `ScanInputs` with batch size 1. Return a dictionary with three tensors of length `seq`:

- `"predicted"`: read off the head's matrix, no scan involved;
- `"measured"`: run `ssd_chunked` twice, with and without a nudge of the head's value at `source`, and divide the change of the head's output by the nudge.
  Use the vector `inputs.X[0, source, head]` as the nudge (that is, double it).
  The change at each position is then a multiple of the same vector. Return that multiple, with its sign;
- `"cut"`: the same measurement, with the arriving state of chunk 1 erased in *both* runs (`cut_chunks`).

Remember that the scan is fed `dt * X`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def impulse_response(inputs: ScanInputs, head: int, source: int, chunk_size: int) -> dict[str, Tensor]:
    """One head's response at every position to a nudge of its value at `source`: predicted, measured, and with the state cut."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    nudge = inputs.X[0, source, head]
    nudged = inputs.X.clone()
    nudged[0, source, head] += nudge

    def response(cut_chunks: Sequence[int]) -> Tensor:
        plain, moved = (
            ssd_chunked(X * inputs.dt[..., None], inputs.log_decay, inputs.B, inputs.C, chunk_size, cut_chunks=cut_chunks)[0]
            for X in (inputs.X, nudged)
        )
        return (moved - plain)[0, :, head] @ nudge / nudge.square().sum()

    return {
        "predicted": layer_matrices(inputs)[0, head, :, source],
        "measured": response(()),
        "cut": response((1,)),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_impulse_response(impulse_response, ScanInputs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - from a change of the output to one signed number</summary>

If $\Delta y = c \, v$ for a known vector $v$, then $c$ is the projection of $\Delta y$ on $v$. A ratio of norms would lose the sign.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We use a new sequence, chunks of 40, so that chunk 1 is exactly the second copy, and a head of layer 4.

**Make a prediction first:** you'll see three curves for a value written at position 12. Before you run it, mark on paper: where is the predicted curve large? Does it always have the same sign?
And what is left of the curve after position 40 when the state is erased there?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ECHO_LAYER, ECHO_HEAD = 4, 19
evaluation = copy_experiment(my_logits, PERIOD, n_seqs=8, seed=2)["repeated"]
echo_inputs = model.scan_inputs(evaluation["tokens"][:1], ECHO_LAYER)
echo = impulse_response(echo_inputs, ECHO_HEAD, SOURCE, chunk_size=PERIOD)
utils.plot_impulse(echo, SOURCE, f"layer {ECHO_LAYER}, head {ECHO_HEAD}: response to one value written at position {SOURCE}")
biggest = echo["measured"][SOURCE + 1 :].abs().argmax().item() + SOURCE + 1
print(f"largest |predicted - measured|: {(echo['predicted'] - echo['measured']).abs().max():.1e}")
print(f"response at position {SOURCE}: {echo['measured'][SOURCE]:+.4f}; largest later response: {echo['measured'][biggest]:+.4f} at position {biggest}")
print(f"largest response after position {PERIOD - 1} with the state erased: {echo['cut'][PERIOD:].abs().max():.1e}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/impulse.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - which parts of this picture had to come out this way, and which could have come out differently?**

<details>
<summary>Answer</summary>

**Had to:** the predicted and the measured curve agree to about $10^{-6}$. That's algebra, the duality from Exercise 3, so it checks your code and says nothing about the model.
The zeros after the join had to be zero as well: with $B$, $C$ and $\Delta$ frozen, the state is the only way from the first copy into the second.

**Could have been different:** the shape. Nothing in the formula says that the response stays below 0.5 for 38 steps and then jumps to 1.66 at exactly the position that needs this value. The trained weights do that.
The response also changes sign along the way, which a softmax attention pattern can't.

And one thing this figure can't tell you: whether the rest of the model uses the jump.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 13 - does the model need it?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-40 minutes on this exercise.
> ```

A diagonal in a heatmap can be there without being used. The test is to remove it (a *knock-out*, or *ablation*) and look at the model's output. In this exercise you write the whole experiment, including the control.

First, the edit. `remove_diagonal(matrix, offset, first_reader)` returns a copy of `[batch, heads, seq, seq]` matrices in which every entry `offset` positions back from a reader is zero, for readers from `first_reader` on.
Nothing else changes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def remove_diagonal(matrix: Tensor, offset: int, first_reader: int) -> Tensor:
    """Zero the entries `offset` positions back from every reader from `first_reader` on."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    edited = matrix.clone()
    readers = t.arange(first_reader, matrix.shape[-1])
    edited[..., readers, readers - offset] = 0
    return edited
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_remove_diagonal(remove_diagonal)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before any averages, look at one sequence. We take the diagonal out of layer 4, in all 24 heads and only for readers in the second copy. The other 23 layers are untouched.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

one_sequence = evaluation["tokens"][:1]
without_layer_4 = model(one_sequence, edit_matrix={4: lambda matrix: remove_diagonal(matrix, PERIOD - 1, PERIOD)})
raw_curves = {
    "untouched": evaluation["log_probs"][0, -PERIOD:],
    "layer 4 without its second diagonal": next_token_log_probs(without_layer_4, one_sequence)[0, -PERIOD:],
}
utils.plot_second_copy(raw_curves, "one sequence")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_knockout.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Is every token hurt by the same amount?

<details>
<summary>Answer</summary>

No. Some tokens drop from almost certain to a log-prob between -4 and -8, and others don't move. So layer 4 matters a lot for some tokens, but it isn't the only way the model has to copy. An average would have hidden that.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the full comparison. Write `knockout_study(model, tokens, period, layers)`. For each layer in `layers`, **one layer at a time**:

- `"diagonal"`: remove the diagonal `period - 1` back, for readers in the second copy, in all heads of that layer;
- `"control"`: leave the diagonal alone and remove *other* entries instead, with at least the same total weight. `remove_same_weight` (given below) does this for you, separately for every head and reader.

For each condition, compute the change of `copy_score` (given below) relative to the untouched model **on the same sequences**. Return a dictionary from the condition to a tensor `[len(layers), n_seqs]`.
A negative number means the edit hurts copying.

An edit of layer 20 doesn't change what layers 0 to 19 do, so use `model.residuals` and `model.run_from`. Running the whole model for 24 layers and two conditions would be 48 model runs.
Starting each one at the edited layer costs as much as 25.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def copy_score(logits: Tensor, tokens: Tensor, start: int) -> Tensor:
    """Mean log-prob of the second copy, per sequence. `start` is its first position; we skip the first few tokens, where
    the model can't know yet that a repeat has begun."""
    return next_token_log_probs(logits, tokens)[:, start + 4 :].mean(dim=1)


def remove_same_weight(matrix: Tensor, edited: Tensor) -> Tensor:
    """The control for an edit that set some entries of `matrix` to zero. Those entries stay. For every head and reader, other
    entries are set to zero instead, largest first, until at least as much weight |M| is gone (or nothing else is left)."""
    budget = (matrix - edited).abs().sum(dim=-1, keepdim=True)
    others, order = edited.abs().sort(dim=-1, descending=True)
    chosen = (others.cumsum(dim=-1) - others < budget) & (others > 0)
    return matrix.masked_fill(t.zeros_like(chosen).scatter(-1, order, chosen), 0)


def knockout_study(model: Mamba2LM, tokens: Tensor, period: int, layers: Sequence[int]) -> dict[str, Tensor]:
    """Change of the copy score when one layer loses its diagonal, or the same weight elsewhere: {"diagonal", "control"} -> [layers, seqs]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    hidden = model.residuals(tokens)
    untouched = copy_score(model(tokens), tokens, period)
    without_diagonal = lambda matrix: remove_diagonal(matrix, period - 1, period)
    edits = {
        "diagonal": without_diagonal,
        "control": lambda matrix: remove_same_weight(matrix, without_diagonal(matrix)),
    }
    changes = {}
    for name, edit in edits.items():
        rows = []
        for layer in layers:
            logits = model.run_from(hidden[layer], layer, edit_matrix={layer: edit})
            rows.append(copy_score(logits, tokens, period) - untouched)
        changes[name] = t.stack(rows)
    return changes
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_knockout_study(knockout_study, Mamba2LM, Mamba2Config)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** your detector found several layers with a strong diagonal. If you remove the diagonal in one of them, will copying suffer in every case? Write down the layer you expect to matter most.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

eval_tokens = evaluation["tokens"]
knockouts = knockout_study(model, eval_tokens, PERIOD, range(24))
labels = {"diagonal": "the diagonal removed", "control": "at least the same weight removed elsewhere (control)"}
damage = {labels[name]: [utils.bootstrap_interval(row) for row in rows] for name, rows in knockouts.items()}
utils.plot_knockouts(damage, panels["period 40"][:, 3])
print(f"untouched copy score: {copy_score(model(eval_tokens), eval_tokens, PERIOD).mean():.2f}")
for layer in MATCHING:
    (mean, low, high), (control, *_) = damage[labels["diagonal"]][layer], damage[labels["control"]][layer]
    print(f"layer {layer:2d}: diagonal removed {mean:+.2f} (95% interval {low:+.2f} to {high:+.2f}); control {control:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/knockouts.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Compare the two rows of the figure. Is there a layer that your detector likes and the model doesn't need?

<details>
<summary>Answer</summary>

Layer 4 stands out: removing its diagonal costs 1.97 (95% interval 1.47 to 2.51). Layers 6, 10, 14, 16 and 19 cost between 0.1 and 0.5 each, and none of their intervals includes 0.
Removing at least the same weight elsewhere changes the score by 0.03 at most in these layers.

**Layer 2 is the surprise.** Its diagonal is among the strongest, and copying doesn't get worse without it (it even gets better by 0.05). A detector tells you that a pattern is there. It doesn't tell you that anyone uses it.

Also compare the sizes: no single layer brings the score anywhere near the first copy's level of about -13. The layers back each other up, which is why we'll edit all of them at once in the next exercise.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 14 - position or content?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-40 minutes on this exercise.
> ```

In everything you've run so far, the second copy had the same order as the first. So "one period back, minus one" and "what followed the earlier copy" were always the same entry, and removing one meant removing the other.

To pull them apart, we change the order. Cut the forty tokens into four blocks of ten, and repeat the blocks in a new order:

```
first copy:   A B C D        second copy:   C A D B
```

Inside a block, the next token is still the one that followed the first time. But no block stands at its old distance any more.

**Make a prediction first:** sketch the matrix of the same head as before, for the reordered sequence. Where is its second diagonal now?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shuffle_blocks(first_copy: Tensor, order: Sequence[int]) -> Tensor:
    """The first copy, followed by its equally long blocks in a new order."""
    blocks = first_copy.unflatten(1, (len(order), -1))
    return t.cat([first_copy, blocks[:, list(order)].flatten(1)], dim=1)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BLOCK_ORDER = (2, 0, 3, 1)
shuffled_tokens = shuffle_blocks(eval_tokens[:, :PERIOD], BLOCK_ORDER)
utils.plot_matrices({
    f"layer {ECHO_LAYER}, head {ECHO_HEAD}: {name}": layer_matrices(model.scan_inputs(sequence[:1], ECHO_LAYER))[0, ECHO_HEAD]
    for name, sequence in {"same order": eval_tokens, "blocks C A D B": shuffled_tokens}.items()
})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/shuffled_matrix.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Pick one of the pieces and work out which block it belongs to.

<details>
<summary>Answer</summary>

The diagonal has broken into four pieces, one per block, and each piece has a distance of its own. The readers at 40 to 49 read block C, whose first copy stands at 20 to 29, so their piece is only 19 back.
The next block, A, has moved away from its first copy, and its piece is 49 back. The last two are 29 and 59 back. There is nothing left at 39.

So the pattern follows the content. That still leaves the question from the last exercise: does the model *use* it?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now you build the test. First, `successor_mask(tokens)`: for `[batch, seq]` tokens it returns a boolean `[batch, seq, seq]` tensor.
The entry `[b, t, s]` is true if position `s` is not later than `t`, and the token just before `s` is the same as the token at `t`.
These are the entries that a lookup by content needs, wherever they are.

Then `shuffle_study(model, tokens, period, readers, layers)`. It runs the model four times, each time with one edit in *every* layer of `layers` at once:

- `"untouched"`: no edit;
- `"old distance"`: remove the diagonal `period - 1` back, for readers in the second copy;
- `"same weight"`: a control for the last one. Remove at least as much weight as `"content"` does, from other entries;
- `"content"`: remove the entries of your `successor_mask`.

Return a dictionary from these names to the result of `score_successors` (given below) at `readers`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def score_successors(logits: Tensor, tokens: Tensor, readers: Tensor, step: int = 1) -> tuple[Tensor, Tensor]:
    """For every reader, the log-prob of the token `step` positions on, and whether it is the model's top guess: [n_seqs, readers] each."""
    log_probs = logits[:, readers].log_softmax(dim=-1)
    targets = tokens[:, readers + step]
    return log_probs.gather(-1, targets[..., None]).squeeze(-1), log_probs.argmax(dim=-1) == targets


def successor_mask(tokens: Tensor) -> Tensor:
    """True at [b, t, s] if s <= t and the token just before s equals the token at t: [batch, seq, seq]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch, seq = tokens.shape
    mask = t.zeros(batch, seq, seq, dtype=t.bool)
    mask[:, :, 1:] = tokens[:, :, None] == tokens[:, None, :-1]
    return mask.tril()
    # END SOLUTION


def shuffle_study(
    model: Mamba2LM, tokens: Tensor, period: int, readers: Tensor, layers: Sequence[int]
) -> dict[str, tuple[Tensor, Tensor]]:
    """Scores at `readers` when entries at the old distance, with the same weight, or with the same content are removed."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mask = successor_mask(tokens)[:, None]  # the same for every head
    without_content = lambda matrix: matrix.masked_fill(mask, 0)
    edits = {
        "untouched": None,
        "old distance": lambda matrix: remove_diagonal(matrix, period - 1, period),
        "same weight": lambda matrix: remove_same_weight(matrix, without_content(matrix)),
        "content": without_content,
    }
    results = {}
    for name, edit in edits.items():
        logits = model(tokens, edit_matrix=None if edit is None else dict.fromkeys(layers, edit))
        results[name] = score_successors(logits, tokens, readers)
    return results
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_successor_mask(successor_mask)
    tests.test_shuffle_study(shuffle_study, Mamba2LM, Mamba2Config)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - building the mask without a loop</summary>

Compare every reader's token with every written position's token first, which gives a `[batch, seq, seq]` table of matches. Then ask how the entries you want are placed relative to that table.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We score five predictions per block: the reader has seen at least five tokens of the block, so it had a chance to notice where it is, and the token it has to predict is still in the same block.

**Make a prediction first:** write down one number for each of the four versions: in how many of the 160 cases (20 per sequence) is the right token the model's top guess?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

block_length = PERIOD // len(BLOCK_ORDER)
READERS = t.cat([t.arange(start + 4, start + block_length - 1) for start in range(PERIOD, 2 * PERIOD, block_length)])
shuffle_results = shuffle_study(model, shuffled_tokens, PERIOD, READERS, MATCHING)
print(f"{'removed':>14s}   mean log-prob (95% interval)   right token is the top guess")
for name, (log_probs, is_top) in shuffle_results.items():
    mean, low, high = utils.bootstrap_interval(log_probs.mean(dim=1))
    print(f"{name:>14s}   {mean:7.2f} ({low:.2f} to {high:.2f}){'':8s}   {int(is_top.sum())} of {is_top.numel()}")

# How much weight does each edit remove? Measured in the untouched model, for readers in the second copy.
by_content, removed = successor_mask(shuffled_tokens)[:, None], {"old distance": 0.0, "same weight": 0.0, "content": 0.0}
for layer, hidden in enumerate(model.residuals(shuffled_tokens)):
    if layer in MATCHING:
        block = model.backbone.layers[layer]
        matrix = layer_matrices(block.mixer.scan_inputs(block.norm(hidden)))
        without_content = matrix.masked_fill(by_content, 0)
        for name, edited in {
            "old distance": remove_diagonal(matrix, PERIOD - 1, PERIOD),
            "same weight": remove_same_weight(matrix, without_content),
            "content": without_content,
        }.items():
            removed[name] += float((matrix - edited).abs()[:, :, PERIOD:].sum() / matrix.abs()[:, :, PERIOD:].sum()) / len(MATCHING)
print("share of the weight removed, mean over layers: " + ", ".join(f"{name} {share:.0%}" for name, share in removed.items()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SHUFFLE</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you conclude?** Which description of the diagonal survives, and what does the "same weight" row protect you from?

<details>
<summary>Answer</summary>

**Content.** Without the entries that lead to whatever followed the earlier copy, the log-prob falls from -0.40 to -12.50 (95% interval -12.72 to -12.24), and the right token is never the top guess.
Before, it was 157 times out of 160.
The entries at the old distance can go, and nothing changes: 157 out of 160 again.

On its own that would be a weak comparison. Now that the blocks have moved, there is hardly anything left at the old distance: 1% of the weight, against 14% for the content entries.
So one edit removed a lot and the other almost nothing.
The "same weight" row closes this gap. It removes 17%, always the largest of the other entries, and the model still gets 156 out of 160.

What this doesn't show: we edited seven layers at once, so you know which entries matter, but not how the layers share the work.
And every reader we scored had already seen at least five tokens of its block. In principle a layer could work out the distance for this block from those, and use that. It would land on the same entries.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 15 - your figure

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

You now have three pieces of evidence: the pattern, one write followed through it, and what happens to the model's guesses when you remove the pattern.
Put them side by side, so that someone who hasn't done this lesson could follow the argument. All three panels will show the reordered sequence.

Write `plot_evidence(matrix, echo, source, study)`. It returns a matplotlib figure with three axes, in this order:

1. the size of one head's matrix entries as a heatmap, with the reading position on the vertical axis;
2. the three curves of `echo` against the reading position, with a legend. Two of them lie on top of each other, so choose markers that let you see both. Mark `source` with a vertical line;
3. one upright bar for every condition in `study` (what `shuffle_study` returns): the mean log-prob, with its 95% interval over sequences.
   `utils.bootstrap_interval(values)` takes one number per sequence and returns `(mean, low, high)`.
   Write next to each bar how often the right token was the top guess.

The test checks the numbers you draw, the intervals and the line at `source`. Labels, colors and layout are up to you.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def plot_evidence(
    matrix: Tensor, echo: dict[str, Tensor], source: int, study: dict[str, tuple[Tensor, Tensor]]
) -> plt.Figure:
    """The pattern, one write followed through it, and the model's guesses after each edit."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(18, 5), width_ratios=(1, 1.4, 1.2))
    size = matrix.abs()
    left.imshow(size, cmap="magma", vmin=0, vmax=float(size.quantile(0.995)))
    left.set(title="Where the head looks: |M|", xlabel="written position s", ylabel="reading position t")

    for (name, curve), style in zip(echo.items(), ("-", "o", "x")):
        middle.plot(curve, style, ms=4, label="state erased at the join" if name == "cut" else name)
    middle.axvline(source, color="black", ls=":", lw=1)
    middle.set(title=f"One value, written at position {source}", xlabel="reading position t", ylabel="response per unit written")
    middle.legend(frameon=False)

    for place, (name, (log_probs, is_top)) in enumerate(study.items()):
        mean, low, high = utils.bootstrap_interval(log_probs.mean(dim=1))
        right.bar(place, mean, width=0.6, color="#d1495b" if name == "content" else "#8d99ae")
        right.vlines(place, low, high, color="black", lw=1.5)
        right.text(place, 0.3, f"{is_top.float().mean():.0%} right", ha="center")
    right.set_xticks(range(len(study)), [name.replace(" ", "\n") for name in study])
    right.set(title="Blocks reordered: which entries does the model need?", xlabel="entries removed", ylabel="mean log-prob of the right token")
    right.set_ylim(top=1.5)
    figure.tight_layout()
    return figure
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_plot_evidence(plot_evidence)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the second panel repeats Exercise 12 on the reordered sequence. There, the value written at position 12 came back at position 51. Where will it come back now, with the blocks in the order C A D B?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

shuffled_inputs = model.scan_inputs(shuffled_tokens[:1], ECHO_LAYER)
shuffled_echo = impulse_response(shuffled_inputs, ECHO_HEAD, SOURCE, chunk_size=PERIOD)
figure = plot_evidence(layer_matrices(shuffled_inputs)[0, ECHO_HEAD], shuffled_echo, SOURCE, shuffle_results)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1200">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - where does the value come back, and why there? Which claim does each panel support, and what would be missing without the third?**

<details>
<summary>Answer</summary>

At position 71. Position 12 lies in block B, which is now the last block and starts at 70. The token before position 12 is the second one of its block, so it is read again at 71.
At 51, where the value came back before, there is nothing special any more.

The first panel shows *where* a head looks, and the second that a value written once really arrives at the position that needs it, by way of the state.
Both are about one head of one layer, and neither says that the model's predictions depend on it.

The third panel is about the predictions. It has the weakest link to the mechanism, since it edits seven layers at once, and the strongest one to the behaviour. You need all three.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 16 - move the diagonal

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

One more test, of a different kind. So far you've made the model fail. Can you make it do something *specific and wrong*?

If the values are found by their keys, then filing them under the wrong keys should bring back the wrong value.
We shift the keys by one position: the value written at position $s$ now gets the key that belonged to position $s - 1$.
The values, the queries, the fades and all the weights stay as they are.

Write `shift_keys(inputs, by)`: a new `ScanInputs` with position `s` holding the key that was at `s - by`. The first `by` positions get a key of zeros.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shift_keys(inputs: ScanInputs, by: int) -> ScanInputs:
    """File the value of position s under the key of position s - by."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    keys = t.zeros_like(inputs.B)
    keys[:, by:] = inputs.B[:, : inputs.B.shape[1] - by]
    return replace(inputs, B=keys)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_shift_keys(shift_keys, ScanInputs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we're back to forty tokens repeated in the same order, `... A B C D E ...` and later `... A B C D E ...` again. The model has just read the second `B`, and normally says `C`.
Now we shift the keys by one in the layers your detector found.
Follow the query of the second `B`: which position does it match now, and which token's value does it bring back? Write down what the model will say.

As a control, we make the same shift in all the *other* layers, the ones your detector did not pick.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

STEPS = (0, 1, 2, 3)
SECOND_COPY = t.arange(PERIOD + 4, 2 * PERIOD - max(STEPS))


def edited_candidates(layers: Sequence[int], edit_inputs=None, edit_matrix=None) -> dict[int, tuple[Tensor, Tensor]]:
    """With one edit in every layer of `layers`: `score_successors` for the token k positions after the reader, for k in STEPS."""
    edits = {"edit_inputs": edit_inputs, "edit_matrix": edit_matrix}
    logits = model(eval_tokens, **{name: dict.fromkeys(layers, edit) for name, edit in edits.items() if edit is not None})
    return {step: score_successors(logits, eval_tokens, SECOND_COPY, step) for step in STEPS}


candidates = {
    "intact": edited_candidates([]),
    "diagonal removed": edited_candidates(MATCHING, edit_matrix=lambda m: remove_diagonal(m, PERIOD - 1, PERIOD)),
    "keys shifted, other layers": edited_candidates(OTHERS, edit_inputs=lambda inputs: shift_keys(inputs, 1)),
    "keys shifted": edited_candidates(MATCHING, edit_inputs=lambda inputs: shift_keys(inputs, 1)),
}
print(f"the token k positions after the one just read: mean log-prob (top guess at how many of {SECOND_COPY.numel() * len(eval_tokens)} positions)")
print(f"{'':>26s}" + "".join(f"{f'k = {step}':>15s}" for step in STEPS))
for name, scores in candidates.items():
    print(f"{name:>26s}" + "".join(f"{log_probs.mean():9.2f} ({int(is_top.sum()):3d})" for log_probs, is_top in scores.values()))
(right, _), (one_too_far, _), (before, _) = candidates["keys shifted"][1], candidates["keys shifted"][2], candidates["intact"][2]
print("keys shifted: k = 2 beats k = 1 at {} positions, on average by {:.2f} (95% interval {:.2f} to {:.2f})".format(
    int((one_too_far > right).sum()), *utils.bootstrap_interval((one_too_far - right).mean(dim=1))
))
print(f"k = 2 before and after the shift: geometric mean probability x{(one_too_far - before).mean().exp():.0f}, "
      f"ordinary mean x{one_too_far.exp().mean() / before.exp().mean():.0f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SHIFT</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you conclude?** Did the model do what your explanation predicts? How far would you go in saying so?

<details>
<summary>Answer</summary>

The right token is lost (from -0.25 to -11.75), and the token one step too far gains the most, from -14.86 to -7.62. It beats the right one at 232 of 264 positions, on average by 4.13 (95% interval 3.80 to 4.52).
Removing the diagonal doesn't do this: there, all four candidates end up between -10.50 and -12.63. And the same shift in the other 17 layers changes next to nothing.

Now look at the numbers in brackets. The token you predicted is the model's top guess at only 28 of 264 positions. Everywhere else it says something that isn't in this table at all.
Be careful with "about 1,400 times more likely", too. That is a geometric mean, which is what you get when you average log-probs. The ordinary mean of the probability rises by a factor of 98.

So the shift pushes the model in the direction that the explanation predicts, but it doesn't make it say the wrong token with confidence.
This supports the idea that values are filed under their keys, and it is less clean than the last experiment:
moving the keys changes what every position reads, and the later layers then compute their own keys and queries from the result.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Try it yourself - shift further, or in one layer only

`TRY_BY` can be 1 or 2. Predict which `k` gains most each time. For `TRY_LAYERS`, try a single layer such as `[4]`: is one layer enough to send the model to the wrong token?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TRY_BY, TRY_LAYERS = 2, MATCHING
tried = edited_candidates(TRY_LAYERS, edit_inputs=lambda inputs: shift_keys(inputs, TRY_BY))
print(f"keys shifted by {TRY_BY} in layers {TRY_LAYERS}")
print("   ".join(f"k = {step}: {log_probs.mean():.2f} ({int(is_top.sum())})" for step, (log_probs, is_top) in tried.items()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TRY</pre>

Now `k = 3` gains the most: the values are filed two positions off, and the model leans two tokens too far. The effect is weaker than for a shift of one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Seven layers have a diagonal that points to the token after the earlier copy. It moves with the period, so it isn't a fixed delay.
- One write is followed by a small response for 38 steps and a large one at the position that needs it. Erase the state at the join and the response after it is gone.
- Removing the diagonal from layer 4 hurts copying most. Layer 2 has the diagonal as well, and copying doesn't need it.
- Reorder the blocks, and the diagonal breaks into pieces that follow the content. Without those entries the model gets 0 of 160 right.
  Without the entries at the old distance, or without as much weight elsewhere, it still gets at least 156.
- Shift the keys by one position, and the token one step too far gains the most. It usually beats the right one, but it is rarely the top guess.

So in these layers, what matters is the entries that lead from a token to whatever followed its earlier copy, wherever that is. How the layers share the work, and how each key is computed, is still open.

All of this happens in a state of fixed size. That can't work forever. What makes it stop?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ What ends the memory?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A Transformer's list of past tokens has no limit except its context window. The state you've been editing has a fixed size, so at some point copying must fail. When, and why?

Let's first find where it fails. We keep the forty tokens and put a filler of 320 tokens between the two copies. One filler is random tokens.
The other is a single token repeated 320 times, so the second copy is exactly as far away, but almost nothing happens in between.

**Make a prediction first:** will the model still copy after 320 random tokens? And after 320 times the same token?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gap_generator = t.Generator().manual_seed(3)
first_copy = t.randint(100, 50_000, (4, PERIOD), generator=gap_generator)
random_filler = t.randint(100, 50_000, (4, 320), generator=gap_generator)
fillers = {"random tokens": random_filler, "one token, repeated": t.full_like(random_filler, 253)}


def second_copy_log_probs(filler: Tensor) -> Tensor:
    """Per-token log-probs of the second copy, after `filler`: [n_seqs, period]."""
    gap_tokens = t.cat([first_copy, filler, first_copy], dim=1)
    return next_token_log_probs(model(gap_tokens), gap_tokens)[:, -PERIOD:]


at_320 = {name: second_copy_log_probs(filler) for name, filler in fillers.items()}
utils.plot_second_copy({name: curves[0] for name, curves in at_320.items()}, "one sequence, 320 tokens of filler between the copies")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_gap.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Does the memory fade evenly, or does it lose some tokens and keep others?

<details>
<summary>Answer</summary>

It loses some tokens and keeps others. After 320 random tokens, many of the forty are still predicted almost perfectly, while others in between drop to a log-prob of -4 or lower.
After 320 copies of one token, nearly all of them survive.

That's one sequence, so let's measure.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the averages, for four sequences and four distances:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

GAPS = [0, 80, 160, 320]
by_filler = {
    name: [(at_320[name] if gap == 320 else second_copy_log_probs(filler[:, :gap]))[:, 5:].mean(dim=1) for gap in GAPS]
    for name, filler in fillers.items()
}
print(f"{'gap':>22s}" + "".join(f"{gap:>8d}" for gap in GAPS))
for name, rows in by_filler.items():
    print(f"{name:>22s}" + "".join(f"{row.mean():8.2f}" for row in rows))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                   gap       0      80     160     320
         random tokens   -0.25   -0.20   -0.39   -1.44
   one token, repeated   -0.25   -0.17   -0.17   -0.19</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Distance alone is not the problem: something about the random filler is. Here are two explanations:

- **Forgetting.** Every token fades the state. After enough random tokens, the first copy has faded away.
- **Crowding** (the literature says *interference*). Every token also writes, under a key of its own. Nothing makes sure that the filler's keys stay clear of the one a reader is looking for.
  Each key that overlaps with it a little adds a little of the wrong value, and with 320 of them that can add up.

You might think the table has already decided for crowding, since both fillers have the same length. It hasn't.
The step size $\Delta$ sets both how much a token fades the state and how much it writes, and the model chooses it token by token:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def step_sizes_and_survival(filler: Tensor) -> tuple[list[float], float]:
    """In the matching layers: the mean step size in the first copy, filler and second copy (without the first five tokens of
    each), and how much of the first copy the filler's fades leave, in the 12 slowest-fading heads of each layer."""
    gap_tokens = t.cat([first_copy, filler, first_copy], dim=1)
    steps, survival = [], []
    for layer, hidden in enumerate(model.residuals(gap_tokens)):
        if layer in MATCHING:
            block = model.backbone.layers[layer]
            inputs = block.mixer.scan_inputs(block.norm(hidden))
            steps.append(t.stack([part[:, 5:].mean() for part in inputs.dt.split([PERIOD, filler.shape[1], PERIOD], dim=1)]))
            left = inputs.log_decay[:, PERIOD:-PERIOD].sum(dim=1).exp().mean(dim=0)
            survival.append(left.topk(12).values.mean())
    return t.stack(steps).mean(dim=0).tolist(), float(t.stack(survival).mean())


print(f"{'320 tokens of':>22s}   step size: first copy   filler   second copy   | left of the first copy")
for name, filler in fillers.items():
    (first, middle, second), left = step_sizes_and_survival(filler)
    print(f"{name:>22s}   {first:21.2f}   {middle:6.2f}   {second:11.2f}   | {left:.0%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">         320 tokens of   step size: first copy   filler   second copy   | left of the first copy
         random tokens                    1.18     0.98          0.43   | 46%
   one token, repeated                    1.18     0.74          0.57   | 73%</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The repeated token is easier on the memory in *both* ways: its steps are smaller, so it writes less and fades the state less. (Look at the second copy's step size, too. We'll leave that one for you to think about.)

To separate the two explanations, we have to change one without the other. In a recurrent network we can, because fading and writing are two separate terms of the update.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 17 - forgetting or crowding?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-40 minutes on this exercise.
> ```

**First, without code.** Take the random filler at 320 tokens. During the filler, and only in the layers your detector found, we can switch off fading (the state is kept as it is), writing (nothing is added), or both.
Copy this table and fill in what each explanation predicts, "better", "worse" or "no change" compared with the first row:

| during the filler | if it is forgetting | if it is crowding |
|---|---|---|
| fades and writes (untouched) | - | - |
| writes, but doesn't fade | ? | ? |
| fades, but doesn't write | ? | ? |
| neither | ? | ? |

Which row would tell the two apart? Which one tells you nothing?

<details>
<summary>Answer</summary>

If it is forgetting, the second row is better and the third changes nothing. If it is crowding, it is the other way round, or the second row is even worse, because nothing clears the filler away.
The last row removes both causes, so it is better under either explanation. It can't separate them, but it is a useful check: if even that row doesn't recover, the cause is somewhere else.
</details>

**Now write it.** `edit_gap(inputs, gap, fade, write)` returns a new `ScanInputs`. `gap` is a slice of positions. If `fade` is false, the state doesn't fade at these positions.
If `write` is false, these positions add nothing to the state.
Leave everything else alone, including the skip connection's `X`.

`gap_study(model, first_copy, filler, layers)` builds the sequences (first copy, filler, first copy), runs the four versions with the edit in every layer of `layers`,
and returns a dictionary from `(fade, write)` to the copy scores, `[n_seqs]`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def edit_gap(inputs: ScanInputs, gap: slice, fade: bool, write: bool) -> ScanInputs:
    """Switch off fading, writing or both at the positions in `gap`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    log_decay, keys = inputs.log_decay.clone(), inputs.B.clone()
    if not fade:
        log_decay[:, gap] = 0
    if not write:
        keys[:, gap] = 0
    return replace(inputs, log_decay=log_decay, B=keys)
    # END SOLUTION


def gap_study(
    model: Mamba2LM, first_copy: Tensor, filler: Tensor, layers: Sequence[int]
) -> dict[tuple[bool, bool], Tensor]:
    """Copy scores for the four combinations of (fade, write) during the filler: [n_seqs] each."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    tokens = t.cat([first_copy, filler, first_copy], dim=1)
    second_start = first_copy.shape[1] + filler.shape[1]
    gap = slice(first_copy.shape[1], second_start)
    scores = {}
    for fade in (True, False):
        for write in (True, False):
            edit = lambda inputs, fade=fade, write=write: edit_gap(inputs, gap, fade, write)
            logits = model(tokens, edit_inputs=dict.fromkeys(layers, edit))
            scores[fade, write] = copy_score(logits, tokens, second_start)
    return scores
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_edit_gap(edit_gap, ScanInputs)
    tests.test_gap_study(gap_study, Mamba2LM, Mamba2Config)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - how can a position write nothing without touching `X`?</summary>

What is added to the state is the value *times the key*. And remember what a log-decay of 0 means.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

study = gap_study(model, first_copy, random_filler, MATCHING)
CELL_NAMES = {(True, True): "fades, writes\n(untouched)", (False, True): "writes,\ndoesn't fade", (True, False): "fades,\ndoesn't write", (False, False): "neither"}
cells = {CELL_NAMES[key]: utils.bootstrap_interval(study[key]) for key in CELL_NAMES}
utils.plot_gaps(GAPS, {name: [utils.bootstrap_interval(row) for row in rows] for name, rows in by_filler.items()}, cells, max(GAPS))
for name, (mean, low, high) in cells.items():
    print(f"{name.replace(chr(10), ' '):>28s}: {mean:6.2f}  (95% interval {low:.2f} to {high:.2f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/gaps.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you conclude?** One of the bars is worse than doing nothing at all. What does it say about why the model fades its state in the first place?

<details>
<summary>Answer</summary>

**Crowding.** Without writing, the score is -0.17, as good as with no gap at all (-0.25), although the layers still fade the first copy.
Without fading, the score drops to -4.52, clearly worse than the untouched -1.44: nothing has been lost, but 320 useless entries now sit in the state at full strength. The intervals of these three don't overlap.

So fading isn't the enemy of memory here. It's how the state gets rid of what it no longer needs, and it is worth losing a bit of the first copy for it.

What this doesn't show: we tested one distance, four sequences, and edited seven layers. At much longer distances fading may well become the limit.
And the versions differ in more than the one thing we switched. Once an early layer stops writing, the later layers read something else and choose other step sizes, so their fades change as well.
"Fades, doesn't write" is not the untouched fading with only the writing taken out.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What we know, and how we found it

| Claim | The experiment behind it | What would have shown it wrong |
|---|---|---|
| A recurrent model copies forty random tokens | Repeated sequence against a fresh second half (Exercise 1) | Both curves near the uniform guess |
| The value sits in the state while the output shows nothing | One erased position, and the unrolled recurrence (Exercises 2 and 3) | No echo, or an echo in the control |
| The pattern has no fixed delay | The diagonal's offset at two periods (Exercise 11) | The same offset at both periods |
| The state carries it across the join | One nudge, with and without the state erased (Exercise 12) | A response that survives the cut |
| Copying needs the diagonal, but not every layer's | Knock-outs, against removing the same weight elsewhere (Exercise 13) | The control hurting as much, or no damage |
| The entries that matter follow the content, not the distance | Blocks reordered, then three ways to remove entries (Exercise 14) | Damage at the old distance, or none from the content entries |
| Values are filed under their keys | Keys shifted by one, in the matching and in the other layers (Exercise 16) | The next-but-one token gaining nothing |
| At 320 random tokens, crowding hurts more than forgetting | Fading and writing switched off separately (Exercise 17) | "Doesn't fade" being the version that recovers |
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
You've watched a recurrent model copy, found the diagonal behind it, moved it, and separated forgetting from crowding. We ran five more experiments with the same code and haven't shown you any of them.
Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a method, you can say what it will do in a setting you haven't tried.
A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing. The ranking earns one point per correctly ordered pair. There are 18 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Cut one chunk's memory &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 4 you erased the state that arrived at chunk 1 of 2, and the response after the join disappeared.

**This question changes.** The length is 64, in four chunks of 16, and we erase the state that arrives at chunk 2 (counting from 0). No fade is zero and no query is exactly perpendicular to a key.

```diff
- ssd_chunked(X, log_decay, B, C, chunk_size=40, cut_chunks=(1,))   # length 80
+ ssd_chunked(X, log_decay, B, C, chunk_size=16, cut_chunks=(2,))   # length 64
```

**Think of the matrix of the cut operator. Of the entries that were not zero before, what fraction is zero now?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.3 | 0.3 to 0.45 | 0.45 to 0.6 | above 0.6 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Half of the heads &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 4 you removed the diagonal 39 positions back from all 24 heads of every layer your detector found, and copying collapsed.

**This question changes.** In each of these layers we rank the heads by how fast their state fades (the mean `log_decay`), and remove the diagonal only from the 12 heads that fade **fastest**.

```diff
- lambda m: remove_diagonal(m, PERIOD - 1, PERIOD)                       # all 24 heads
+ lambda m: remove_diagonal(m, PERIOD - 1, PERIOD) for 12 of the heads   # the fastest-fading half
```

**What share of the full collapse is left?** That is, the drop of the copy score with 12 heads edited, divided by the drop with all 24 edited.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.35 | 0.35 to 0.6 | 0.6 to 0.85 | above 0.85 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. The same tokens in another order &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 6 points

**From the lesson.** In Part 5 you put random tokens between the two copies. At 160 tokens copying still worked, and at 320 it had become unreliable.

**This question changes.** What the filler is made of. A *shuffled* filler contains only the forty tokens of the first copy, in a new random order every forty tokens.

```diff
- filler = random_filler[:, :160]            # RANDOM160
- filler = random_filler[:, :320]            # RANDOM320
+ filler = 4 shuffled versions of first_copy   # SHUFFLED160
+ filler = 8 shuffled versions of first_copy   # SHUFFLED320
```

**Rank `RANDOM160`, `RANDOM320`, `SHUFFLED160` and `SHUFFLED320` by copy score, worst first, writing `=` for runs within 0.3 of each other.**
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Three copies &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 4 you removed the diagonal that leads from the second copy to the first.

**This question changes.** The forty tokens now come three times in a row. A reader in the third copy has two earlier places to look at: 39 back (the second copy) and 79 back (the first copy).
In the layers your detector found, we remove only the diagonal to the **first** copy, 79 back, for readers in the third copy. The way to the second copy stays open.

```diff
- model(two_copies,   edit: remove_diagonal(m, PERIOD - 1, PERIOD))
+ model(three_copies, edit: remove_diagonal(m, 2 * PERIOD - 1, 2 * PERIOD))
```

**What is the copy score of the third copy?** That is `copy_score` as before: the mean log-prob of its tokens 6 to 40. The first five are left out. (Untouched, it is about -0.1. A uniform guess over the vocabulary is -10.8.)

| a | b | c | d | e |
|---|---|---|---|---|
| below -12 | -12 to -8 | -8 to -4 | -4 to -1 | above -1 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Shift both &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Exercise 16 you shifted the keys by one position in the layers your detector found, and the model stopped predicting the right token.

**This question changes.** We shift the keys by one *and* the queries by one, in the same direction: position `s` files under the key of `s - 1`, and position `t` asks with the query of `t - 1`.

```diff
- edit: B[s] <- B[s - 1]
+ edit: B[s] <- B[s - 1]  and  C[t] <- C[t - 1]
```

**What is the copy score of the second copy?** Again `copy_score`: the mean log-prob of its tokens 6 to 40, without the first five. (Untouched, it is about -0.2.)

| a | b | c | d | e |
|---|---|---|---|---|
| below -12 | -12 to -8 | -8 to -4 | -4 to -1 | above -1 |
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

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # a ranking, worst first, such as "RANDOM160 < RANDOM320 = SHUFFLED160 < SHUFFLED320"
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
# ! TAGS: [main]

quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("a", points=2),
    "Q3": Ranking("SHUFFLED320 < SHUFFLED160 < RANDOM320 < RANDOM160"),
    "Q4": Interval("b", points=4),
    "Q5": Interval("e", points=4),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: cut one chunk's memory</summary>

1,024 of the 2,080 entries on or below the diagonal: **0.492**.

**Answer: d.**

**The mental model.** Erasing the state at position 32 cuts every path from a write before 32 to a read at 32 or later.
That is a full 32 by 32 block, much more than the chunk where the cut happens: what's erased doesn't come back in chunk 3 either.

If you chose b, you counted only the readers inside chunk 2 (512 entries), or divided by the whole square including its empty half. Both give 0.25.
If you chose e, you forgot that chunks 2 and 3 still see what they write themselves.
</details>

<details>
<summary>Reveal - Q2: half of the heads</summary>

Copy score: untouched -0.22, diagonal removed from all 24 heads -12.55, from the 12 fastest -0.10, from the 12 slowest -12.40. The share left with the fastest half edited is **-0.01**: no damage at all.

**Answer: a.**

**The mental model.** All heads share the match, so all of them have the diagonal in $C_t \cdot B_s$. But an entry of $M$ is the match *times the fade*.
After 39 steps nothing is left in a fast-fading head, as you saw in layer 4, head 8, so there is nothing to remove. The memory lives in the slow half.

If you chose c, you assumed that heads with the same match do the same work. If you chose e, you may have thought of the fast heads as the strong ones.
</details>

<details>
<summary>Reveal - Q3: the same tokens in another order</summary>

Copy scores: `SHUFFLED320` **-6.05**, `SHUFFLED160` **-3.47**, `RANDOM320` **-1.27**, `RANDOM160` **-0.43**. The 95% intervals don't overlap.

**Answer: SHUFFLED320 < SHUFFLED160 < RANDOM320 < RANDOM160.**

**The mental model.** Crowding is about keys, not about distance. A random token's key may overlap a little with the one the reader is looking for.
In a shuffled copy, the *same* token appears again. Its new key should be a much better match than a random token's, and the value filed under it is the wrong successor.
Half as many shuffled tokens do more damage than 320 random ones.

If you ranked by length only, you thought of forgetting. If you put the shuffled fillers above the random ones, you may have expected that seeing the forty tokens more often helps to remember them.
It helps to know *which* tokens there were, but not their order.
</details>

<details>
<summary>Reveal - Q4: three copies</summary>

Third copy: untouched -0.07, path to the first copy removed **-10.10** (95% interval -10.56 to -9.59), path to the second copy removed -0.13.

**Answer: b.**

**The mental model.** The third copy is read from the *first* one. The second copy is nearer and fresher, but the model hardly wrote it down.
You printed the reason in Part 5: the step size in the second copy was less than half of what it was in the first (here 1.21, 0.53 and 0.39 in copies 1, 2 and 3), and a small step writes little.
Once the model can predict what comes next, there is little news to store.

That's the explanation that fits, but we only measured the step size, we didn't change it. Open question 2 below is the experiment that would test it.

If you chose e, you expected a spare copy to work as a backup. That's the natural guess, and it's right the other way round: remove the path to the second copy and nothing happens.
</details>

<details>
<summary>Reveal - Q5: shift both</summary>

Copy score: untouched -0.22, keys shifted -11.54, keys and queries shifted **-0.37** (95% interval -0.50 to -0.27).

**Answer: e.**

**The mental model.** The entry for reader $t$ and position $s$ now holds the match between the query of $t - 1$ and the key of $s - 1$.
Those two are exactly as far apart as $t$ and $s$, so the entry comes from the same diagonal, one step up.
A diagonal that slides along itself stays where it is: 39 back. What counts is where the keys stand *relative to* the queries.

If you chose a or b, you added up two kinds of damage. The second shift doesn't add to the first, it undoes it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The key runs

This cell reruns every quiz experiment on eight new sequences, prints the numbers the Reveals quote, and checks them against the key above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    quiz_generator = t.Generator().manual_seed(4)
    quiz_copy = t.randint(100, 50_000, (8, PERIOD), generator=quiz_generator)
    two_copies, three_copies = quiz_copy.repeat(1, 2), quiz_copy.repeat(1, 3)

    def quiz_score(tokens: Tensor, start: int, layers: Sequence[int] = (), edit_inputs=None, edit_matrix=None) -> Tensor:
        """Copy score per sequence, with the same edit in every layer of `layers`."""
        edits = {"edit_inputs": edit_inputs, "edit_matrix": edit_matrix}
        logits = model(tokens, **{name: dict.fromkeys(layers, edit) for name, edit in edits.items() if edit is not None})
        return copy_score(logits, tokens, start)

    # Q1: count the entries that the cut removes
    positions = t.arange(64)
    before = positions[:, None] >= positions
    removed = before & (positions[:, None] >= 32) & (positions < 32)
    q1 = float(removed.sum() / before.sum())
    print(f"Q1: {int(removed.sum())} of {int(before.sum())} entries = {q1:.3f}")

    # Q2: the diagonal removed from half of each layer's heads
    half_edits = {"fastest": {}, "slowest": {}}
    for layer in MATCHING:
        order = model.scan_inputs(two_copies, layer).log_decay.mean(dim=(0, 1)).argsort()
        for name, heads in (("fastest", order[:12]), ("slowest", order[12:])):
            keep = t.ones(24, dtype=t.bool)
            keep[heads] = False
            half_edits[name][layer] = lambda matrix, keep=keep: t.where(
                keep[:, None, None], matrix, remove_diagonal(matrix, PERIOD - 1, PERIOD)
            )
    untouched = quiz_score(two_copies, PERIOD)
    collapsed = quiz_score(two_copies, PERIOD, MATCHING, edit_matrix=lambda matrix: remove_diagonal(matrix, PERIOD - 1, PERIOD))
    half = {name: copy_score(model(two_copies, edit_matrix=edit), two_copies, PERIOD) for name, edit in half_edits.items()}
    shares = {name: float((score - untouched).mean() / (collapsed - untouched).mean()) for name, score in half.items()}
    q2 = shares["fastest"]
    print(f"Q2: copy score untouched {untouched.mean():.2f}, all 24 heads {collapsed.mean():.2f}, "
          f"12 fastest {half['fastest'].mean():.2f} (share {q2:.2f}), 12 slowest {half['slowest'].mean():.2f} (share {shares['slowest']:.2f})")

    # Q3: random and shuffled fillers
    random_tokens = t.randint(100, 50_000, (8, 320), generator=quiz_generator)
    shuffled_tokens = t.cat(
        [t.stack([row[t.randperm(PERIOD, generator=quiz_generator)] for row in quiz_copy]) for _ in range(8)], dim=1
    )
    q3 = {}
    for name, filler in {"RANDOM": random_tokens, "SHUFFLED": shuffled_tokens}.items():
        for length in (160, 320):
            sequence = t.cat([quiz_copy, filler[:, :length], quiz_copy], dim=1)
            mean, low, high = utils.bootstrap_interval(quiz_score(sequence, PERIOD + length))
            q3[f"{name}{length}"] = mean
            print(f"Q3: {name}{length} {mean:.2f} (95% interval {low:.2f} to {high:.2f})")

    # Q4: three copies, with the diagonal to the first or to the second copy removed
    q4_runs = {"untouched": quiz_score(three_copies, 2 * PERIOD)}
    for name, offset in {"first copy cut off": 2 * PERIOD - 1, "second copy cut off": PERIOD - 1}.items():
        q4_runs[name] = quiz_score(
            three_copies, 2 * PERIOD, MATCHING, edit_matrix=lambda matrix, offset=offset: remove_diagonal(matrix, offset, 2 * PERIOD)
        )
    q4 = float(q4_runs["first copy cut off"].mean())
    print("Q4: third copy " + ", ".join("{} {:.2f} ({:.2f} to {:.2f})".format(name, *utils.bootstrap_interval(v)) for name, v in q4_runs.items()))
    steps = [part[:, 5:].mean() for layer in MATCHING for part in model.scan_inputs(three_copies, layer).dt.split(PERIOD, dim=1)]
    print("    mean step size in copies 1, 2 and 3: " + ", ".join(f"{t.stack(steps[copy_index::3]).mean():.2f}" for copy_index in range(3)))

    # Q5: keys and queries shifted together
    def shift_both(inputs: ScanInputs) -> ScanInputs:
        queries = shift_keys(replace(inputs, B=inputs.C), 1).B
        return replace(shift_keys(inputs, 1), C=queries)

    q5_runs = {
        "untouched": untouched,
        "keys": quiz_score(two_copies, PERIOD, MATCHING, edit_inputs=lambda inputs: shift_keys(inputs, 1)),
        "both": quiz_score(two_copies, PERIOD, MATCHING, edit_inputs=shift_both),
    }
    q5 = float(q5_runs["both"].mean())
    print("Q5: copy score " + ", ".join("{} {:.2f} ({:.2f} to {:.2f})".format(name, *utils.bootstrap_interval(v)) for name, v in q5_runs.items()))

    utils.plot_quiz_runs({
        "Q1: fraction of entries cut": {"cut": q1, "left": 1 - q1},
        "Q2: diagonal removed from": {"no head": float(untouched.mean()), "12 fastest": float(half["fastest"].mean()),
                                      "12 slowest": float(half["slowest"].mean()), "all 24": float(collapsed.mean())},
        "Q3: filler": {name[:-3] + "\n" + name[-3:]: value for name, value in q3.items()},
        "Q4: third copy": {name.replace(" ", "\n", 1): float(value.mean()) for name, value in q4_runs.items()},
        "Q5: shifted": {name: float(value.mean()) for name, value in q5_runs.items()},
    })

    # The written key must match what these runs produced.
    LOG_PROB_EDGES = (-12, -8, -4, -1)
    edges = {"Q1": (0.15, 0.3, 0.45, 0.6), "Q2": (0.15, 0.35, 0.6, 0.85), "Q4": LOG_PROB_EDGES, "Q5": LOG_PROB_EDGES}
    for question, value in {"Q1": q1, "Q2": q2, "Q4": q4, "Q5": q5}.items():
        letter = "abcde"[sum(value >= edge for edge in edges[question])]
        assert quiz.questions[question].key == letter, f"{question}: the key says {quiz.questions[question].key}, the runs say {letter}"
    q3_key = Ranking.from_values(q3, eps=0.3).key_text
    assert quiz.questions["Q3"].key_text == q3_key, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
    print("The written key matches the key runs.")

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

One panel per question. **Q1:** just under half of the entries are cut. **Q2:** the fastest half of the heads can lose the diagonal at no cost, and the slowest half carries almost all of it.
**Q3:** both shuffled fillers are worse than both random ones, whatever the length.
**Q4:** only the path to the *first* copy matters. **Q5:** shifting the keys breaks copying, and shifting the queries as well repairs it.
</details>

## What this quiz tested

- Q1: that the state is the only path across a chunk boundary, for every later reader.
- Q2: that a head needs the match *and* a slow fade.
- Q3: that crowding is a competition between keys.
- Q4: that the model decides how much to write, token by token.
- Q5: that a lookup depends on where keys stand relative to queries.

**Try it yourself - reproduce one result.** Does a single shuffled copy already hurt? Run `quiz_score(t.cat([quiz_copy, shuffled_tokens[:, :40], quiz_copy], dim=1), 80)` in a new cell, and compare its mean with `untouched.mean()`.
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

Pick one. We don't know the answers to any of these.

1. **A diagonal nobody needs.** Layer 2 has one of the strongest diagonals in the model, and removing it doesn't hurt copying. What is it for?
   Try removing it together with layer 4's, or look for a kind of text on which its removal does hurt.
2. **When does the model decide that something isn't news?** You printed a step size that drops in the second copy. Where in the model is that decided?
   Plot `dt` for one sequence, layer by layer, against the position in the second copy.
   Then freeze it: replace `dt` and `log_decay` in the second copy with the values from the first copy (use `edit_inputs`), and repeat the three-copies question from the quiz.
3. **What does it say instead?** With the keys shifted by one, the predicted wrong token usually beats the right one, but it is rarely the top guess. What is?
   Look at its top five guesses at one position.
4. **Real text.** Random tokens are the hardest possible material. Take a paragraph with a repeated phrase, and check whether `layer_matrices` shows short pieces of the same diagonal there.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- Everything here is one model, `mamba2-130m`, on sequences of random tokens. We didn't test larger models, natural text, or a hybrid with attention layers.
- "The diagonal is used" is a statement about these edits. Removing entries of a matrix also changes the size of the layer's output.
  The "same weight" control removes at least as much, but from whichever other entries are largest, so it doesn't match everything about the edit.
- In the two-by-two experiment we changed fading or writing only in the layers your detector found. The other layers kept reading the filler as usual.
- The timings are for readable PyTorch on a CPU. They say nothing about the speed of Mamba-2 against Mamba-1 or a Transformer. In practice the whole of Exercise 7 is one compiled GPU kernel, in the authors' `mamba_ssm` package.
- The duality in this form needs one fade per head. With a separate fade per state coordinate, as in Mamba-1, there is still a matrix, but its entries are no longer a match times a fade, and the chunked algorithm doesn't apply.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further reading

- Dao & Gu (2024), [Transformers are SSMs](https://arxiv.org/abs/2405.21060): the Mamba-2 paper. It has the duality you derived, and a compact listing of Exercise 7.
- Olsson et al. (2022), [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895): the same diagonal in Transformers, and what it is good for.
- Ali, Zimerman & Wolf (2024), [The Hidden Attention of Mamba Models](https://arxiv.org/abs/2403.01590): matrices like yours for Mamba-1.
- [1.2] Intro to Mech Interp, if you haven't done it: you'll find induction heads there with the same repeated-tokens experiment.
'''
