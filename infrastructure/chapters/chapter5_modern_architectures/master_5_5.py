# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Exact States and Three Tiny Models", "icon": "1-circle-fill", "subtitle": "(30%)"},
    {"title": "Accuracy Against Test Length", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Decode the Recurrent State", "icon": "3-circle-fill", "subtitle": "(15%)"},
    {"title": "Transplant the State", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(20%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.5] State Tracking in SSMs and Transformers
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
Tell a model whether it has seen an even or odd number of 1s so far. We trained three tiny models on random bit strings of length 16: a Mamba, a Mamba whose state transition is allowed to go negative, and a Transformer of about the same size. Then we tested them on strings up to six times longer.
The negative-eigenvalue Mamba is right 1.000 of the time at length 16 and still 0.988 of the time at length 96.
The plain Mamba (0.747 at length 16) and the Transformer (0.858) don't solve the task even at the length they trained on, and by length 96 they are at 0.543 and 0.561, a little above the 0.504 you'd get by always guessing the commonest answer.

On a second task, bracket depth, the picture is different. All three models are perfect at length 16, but at length 96 the Mamba is still at 0.912 while the Transformer has dropped to 0.350, no better than the majority-class guess of 0.343.
Then we open the plain Mamba trained on brackets.
A probe reads the depth out of its recurrent state (0.943 on held-out length-16 sequences, against 0.295 for a probe fitted to shuffled labels), and copying one sequence's state into another makes the model continue the *other* sequence's depths (match 1.000), where a random edit of the same size gives 0.000.

In this section you will:

- generate two state-tracking tasks with the exact state at every token, and train a Mamba, a Mamba with negative eigenvalues and a Transformer on both;
- plot accuracy against test length for the three models, with a majority-class baseline and a shuffled-label control on the same axes: the signature result of the lesson;
- read the depth out of the Mamba's recurrent state with a linear probe, against a probe fitted to shuffled labels;
- transplant one sequence's recurrent state into another and watch the future follow it, against a random edit of the same size.

The models are tiny (under 10,000 parameters) and train on a CPU in seconds, so you'll train 18 of them. This is a toy: it studies what a small recurrent model can and can't do on two exact tasks, not what a pretrained language model does.
There is no Mamba-3 checkpoint here; the negative-eigenvalue change is the one-line idea behind Mamba-3-style state tracking, applied to the Mamba of 5.3.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [5.3] Mamba from Scratch and [1.1] Transformers from Scratch.

[5.3] builds the Mamba block and its recurrent cache, and [1.1] builds the attention block we use as the matched Transformer.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Exact States and Three Tiny Models

You'll generate two tasks whose answer at every position is known exactly, build the three models (a Mamba, a Mamba whose state transition may be negative, and a matched Transformer) and train each at length 16.

> ##### Learning Objectives
>
> - Generate parity and bracket depth with the exact state at every token
> - Implement the negative-eigenvalue change to a Mamba's state transition, and see why it lets a state flip sign
> - Implement a causal Transformer block of about the same size as the Mamba
> - Write a training loop that supervises every position, and train all three models

### 2️⃣ Accuracy Against Test Length

You'll test the models on sequences up to six times longer than any they trained on, with a majority-class baseline and a shuffled-label control on the same axes. This is the lesson's signature figure.

> ##### Learning Objectives
>
> - Measure accuracy at every position and as a function of test length
> - Compare the three models on both tasks, and say which task each architecture fails
> - Judge a result against a baseline and a control that should fail

### 3️⃣ Decode the Recurrent State

You'll unroll the Mamba one token at a time, save its recurrent state after every token, and fit a linear probe that reads the depth from that state alone.

> ##### Learning Objectives
>
> - Collect the recurrent state at every position with cached one-token steps
> - Fit a closed-form ridge probe, and compare it with a probe fitted to shuffled labels
> - Explain why a probe can be accurate on training lengths and weaker beyond them

### 4️⃣ Transplant the State

You'll copy one sequence's recurrent state into another and check that the future follows, against an edit of the same size in a random direction.

> ##### Learning Objectives
>
> - Build a targeted state transplant and a matched-norm random edit
> - Continue a cached run from an edited cache and score it against the donor
> - Say what a transplant that works by construction does and doesn't show

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. Each changes one thing in a run you made, and you predict the result before you see it.

> ##### Learning Objectives
>
> - Predict how length, task and architecture change accuracy and probe quality
> - Name the result of this lesson that your prediction rests on
> - Find the place where your picture of state tracking breaks

### ☆ Bonus

Hunt the most confident errors, and a list of what this lesson doesn't show, open questions (including a harder task) and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on a CPU: the models have under 10,000 parameters and nothing is downloaded. A full run of the notebook, quiz runs included, took 3 minutes 24 seconds on the CPU of a 24-core Intel Core Ultra 9 285HX laptop; training the 18 models in Parts 1 and 2 takes about two of those minutes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor, nn
from tqdm.auto import tqdm

# Make sure exercises are in the path
chapter = "chapter5_modern_architectures"
section = "part5_state_tracking"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_state_tracking.tests as tests
import part5_state_tracking.utils as utils
from part5_state_tracking.mamba_backbone import MambaConfig, TinyMambaModel

MAIN = __name__ == "__main__"
t.set_num_threads(min(8, t.get_num_threads()))


@dataclass(frozen=True)
class StateTrackingBatch:
    """Token ids, the exact state after each token, and what the tokens mean."""

    tokens: Int[Tensor, "batch seq"]
    states: Int[Tensor, "batch seq"]
    task: str
    vocab: dict[int, str]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Exact States and Three Tiny Models
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two tasks with an exact answer at every token

A **state-tracking** task asks a model to keep a running summary of everything it has read, and to update it one token at a time. We pick two where the right summary is a single small number, so we can write down the answer at every position:

- **Parity.** Each token is a bit. The state after position $t$ is the number of 1s so far, mod 2.
- **Bracket depth.** Token `1` is `(` and token `0` is `)`. The state is the nesting depth: $d_t = \sum_{i \le t} (2x_i - 1)$. We sample the actions at random, but force `(` at depth 0 and `)` at the maximum depth, so every prefix is a valid bracket string and the depth stays in `0..3`.

Both are cheap to check and hard to fake: the answer at position $t$ depends on all earlier tokens, and a model that has only learnt "what usually follows what" does badly.
We train on sequences of length 16 and test on longer ones, which is where a model that memorised 16-step patterns, rather than a rule, gives itself away.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - generate the two tasks

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `generate_bracket_depth_task` and `generate_parity_task`. Both return a `StateTrackingBatch` with the `tokens` (random actions or bits, shape `(batch, seq_len)`) and the exact `states` after every token.
Use one `t.Generator().manual_seed(seed)` for all the randomness, so a `seed` always gives the same batch.

For brackets, sample one proposed action per sequence and position, then override it at the boundaries: at depth 0 the token must be `(`, and at `max_depth` it must be `)`. Update the depth with the token you actually used, and record it.
Clipping the depth after the update would make the label disagree with the tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def generate_bracket_depth_task(batch: int, seq_len: int, *, max_depth: int = 3, seed: int = 0) -> StateTrackingBatch:
    """Random valid bracket actions (1 = open, 0 = close) labelled by the nesting depth after each one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    tokens = t.zeros(batch, seq_len, dtype=t.long)
    states = t.zeros(batch, seq_len, dtype=t.long)
    depth = t.zeros(batch, dtype=t.long)
    for pos in range(seq_len):
        proposed_open = t.randint(0, 2, (batch,), generator=generator).bool()
        open_token = (proposed_open | (depth == 0)) & (depth != max_depth)
        depth = depth + t.where(open_token, 1, -1)
        tokens[:, pos] = open_token.long()
        states[:, pos] = depth
    return StateTrackingBatch(tokens, states, "bracket depth", {0: ")", 1: "("})
    # END SOLUTION


def generate_parity_task(batch: int, seq_len: int, *, seed: int = 0) -> StateTrackingBatch:
    """Random bits labelled by the parity of the number of 1s so far."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    tokens = t.randint(0, 2, (batch, seq_len), generator=generator)
    states = tokens.cumsum(dim=-1) % 2
    return StateTrackingBatch(tokens, states, "parity", {0: "0", 1: "1"})
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_generate_bracket_depth_task(generate_bracket_depth_task)
    tests.test_generate_parity_task(generate_parity_task)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For parity, `tokens.cumsum(dim=-1) % 2` is the whole answer. For brackets, loop over positions with one `depth` tensor of shape `(batch,)`: `open_token = (proposed_open | (depth == 0)) & (depth != max_depth)`, then `depth += where(open_token, +1, -1)` and store it.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

example = generate_bracket_depth_task(batch=1, seq_len=24, max_depth=3, seed=7)
print("brackets:", "".join(example.vocab[int(token)] for token in example.tokens[0]))
print("depths:  ", " ".join(map(str, example.states[0].tolist())))
bits = generate_parity_task(batch=1, seq_len=24, seed=7)
print("bits:    ", " ".join(map(str, bits.tokens[0].tolist())))
print("parity:  ", " ".join(map(str, bits.states[0].tolist())))
utils.plot_exact_trajectory(example.tokens[0], example.states[0], example.vocab, "Bracket depth: the exact state after every token")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/exact_trajectory.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">brackets: ()()((())()()())()()()((
depths:   1 0 1 0 1 2 3 2 1 2 1 2 1 2 1 0 1 0 1 0 1 0 1 2
bits:     1 0 1 0 1 1 1 1 0 1 0 1 0 1 0 0 0 0 1 0 0 0 1 1
parity:   1 1 0 0 1 0 1 0 0 1 1 0 0 1 1 1 1 1 0 0 0 0 1 0</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why a negative number lets a state flip

Mamba keeps one state per channel and updates it as $h_t = a_t\, h_{t-1} + b_t$, where $a_t$ is the *transition*: how much of the old state survives. In Mamba, $a_t = e^{\Delta_t A}$ with $A < 0$, so $a_t$ is always between 0 and 1.

Take a state of 1 and feed it three tokens that add nothing ($b_t = 0$). With a transition in (0, 1) the state can only shrink, and it never changes sign:

| transition $a$ | after 1 token | after 2 | after 3 |
|---|---|---|---|
| 0.9 | 0.9 | 0.81 | 0.73 |
| 0.5 | 0.5 | 0.25 | 0.125 |
| −1 | −1 | 1 | −1 |

Parity wants exactly the last row: every 1 flips the state, and a 0 leaves it alone. A transition that can reach −1 can do it, and one confined to (0, 1) has to fake it, for instance by counting with magnitudes it can't keep exact for long.
The "negative eigenvalue" change used by recent state-space models widens the range of $a_t$ from (0, 1) to (−1, 1) with one line: $a_t \mapsto 2a_t - 1$. Everything else is the same Mamba you built in 5.3.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - let the transition go negative

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

The backbone we supply (the tiny Mamba of 5.3) has one hook: if a block's `transition_map` is set, the scan applies it to the transition `a` before running the recurrence.

Write `negative_eigenvalue_transition(a)`, which maps $a \in (0, 1)$ to $2a - 1 \in (-1, 1)$, and `allow_negative_eigenvalues(model)`, which sets `transition_map` on every layer of `model.backbone` and returns the model.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def negative_eigenvalue_transition(a: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    """Map a transition in (0, 1) to one in (-1, 1): 0 -> -1, 0.5 -> 0, 1 -> 1."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return 2 * a - 1
    # END SOLUTION


def allow_negative_eigenvalues(model: nn.Module) -> nn.Module:
    """Let every Mamba layer in `model.backbone` use transitions in (-1, 1). Returns the model."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    for layer in model.backbone.layers:
        layer.transition_map = negative_eigenvalue_transition
    return model
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_negative_eigenvalues(negative_eigenvalue_transition, allow_negative_eigenvalues)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The first function is one line. For the second, `model.backbone.layers` is a `ModuleList` of blocks, and each block has a `transition_map` attribute that is `None` until you set it.
</details>

<details>
<summary>Help - what does the test check?</summary>

It builds a hand state: a decay so strong that the usual transition is almost 0, and no new input. Under your map the transition is −1, so the state must flip sign at every step and keep its size. It also checks that a model you haven't passed through `allow_negative_eigenvalues` is unchanged.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The Mamba and the matched Transformer

The Mamba is the tiny one from 5.3 (one layer, `d_model=32`, `d_state=8`) with a linear head that outputs one state prediction per token.
The Transformer is the attention block of 1.1 with the same job: two layers of causal attention, with fixed sinusoidal position codes so that it can be *run* on longer sequences than it was trained on.
We choose its width so that the two have about the same number of parameters; a bigger Transformer would be an unfair comparison.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the Mamba classifier

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Write `encode` and `forward`. `self.backbone(input_ids)` returns `(hidden_states, cache)`; the classifier applies `self.head` to the hidden state of **every** position, and returns the hidden states as well when `return_hidden_states=True`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TinyMambaStateClassifier(nn.Module):
    """One-layer Mamba (the tiny one from 5.3) with one state prediction per token."""

    def __init__(self, num_states: int = 4):
        super().__init__()
        config = MambaConfig(
            vocab_size=2, d_model=32, d_inner=64, d_state=8, d_conv=3, dt_rank=4, num_layers=1, tie_word_embeddings=False
        )
        self.backbone = TinyMambaModel(config)
        self.head = nn.Linear(config.d_model, num_states)

    def encode(self, input_ids: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch seq d_model"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        hidden_states, _ = self.backbone(input_ids)
        return hidden_states
        # END SOLUTION

    def forward(self, input_ids: Int[Tensor, "batch seq"], *, return_hidden_states: bool = False):
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        hidden_states = self.encode(input_ids)
        logits = self.head(hidden_states)
        return (logits, hidden_states) if return_hidden_states else logits
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_mamba_state_tracker_shapes(TinyMambaStateClassifier)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the matched Transformer

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

We've written the layers; you write the two `forward` methods.

`TransformerBlock.forward` is pre-norm attention then a pre-norm MLP, each with a residual connection. For the attention:
`self.qkv(self.norm1(x))` holds queries, keys and values side by side; split it into `num_heads` heads, compute `softmax(q kᵀ / sqrt(d_head))` with a **causal mask** (position $i$ may not look at $j > i$), and mix the values.
Write the attention out yourself; don't call `F.scaled_dot_product_attention`.

`TinyTransformerClassifier.forward` embeds the tokens, adds `utils.sinusoidal_positions(seq, d_model)`, runs the blocks, applies the final norm, and returns one prediction per position.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))

    def forward(self, x: Float[Tensor, "batch seq d_model"]) -> Float[Tensor, "batch seq d_model"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        batch, seq, d_model = x.shape
        d_head = d_model // self.num_heads
        q, k, v = (
            z.view(batch, seq, self.num_heads, d_head).transpose(1, 2) for z in self.qkv(self.norm1(x)).chunk(3, dim=-1)
        )
        scores = q @ k.transpose(-1, -2) / d_head**0.5
        future = t.triu(t.ones(seq, seq, dtype=t.bool), diagonal=1)
        mixed = scores.masked_fill(future, float("-inf")).softmax(dim=-1) @ v
        x = x + self.proj(mixed.transpose(1, 2).reshape(batch, seq, d_model))
        return x + self.mlp(self.norm2(x))
        # END SOLUTION


class TinyTransformerClassifier(nn.Module):
    """Two causal attention layers with one state prediction per token, about the size of the tiny Mamba."""

    def __init__(self, num_states: int = 4, d_model: int = 24, num_layers: int = 2, num_heads: int = 2):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(2, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, num_heads) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_states)

    def forward(self, input_ids: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch seq num_states"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        x = self.embed(input_ids) + utils.sinusoidal_positions(input_ids.shape[1], self.d_model)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_transformer_block(TransformerBlock)
    tests.test_tiny_transformer(TinyTransformerClassifier)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Split heads with `z.view(batch, seq, num_heads, d_head).transpose(1, 2)` to get `(batch, heads, seq, d_head)`. The causal mask is `t.triu(t.ones(seq, seq, dtype=t.bool), diagonal=1)`: put `-inf` where it is `True` before the softmax.
Merge heads with `.transpose(1, 2).reshape(batch, seq, d_model)` before `self.proj`.
</details>

<details>
<summary>Help - the causality test fails</summary>

The test changes the last token of a sequence and checks that every earlier output is unchanged. If it fails, an earlier position is reading a later one: the mask is missing, or it masks the wrong triangle (`diagonal=1` keeps a position's own score).
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Training: supervise every position

All three models see a batch of random sequences of length 16 and are trained to predict the exact state at **every** position, not just the last, with cross-entropy and AdamW.
Each step draws a fresh batch (a different seed each step), so there is no train and test set to overfit: the only way to do well is to learn the rule.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the training loop

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `train_state_tracker(model, make_batch, ...)`. `make_batch(batch, seq_len, seed)` returns a `StateTrackingBatch`.
For each step, draw a batch with seed `seed + step`, compute the cross-entropy between the logits at **all** positions and the exact states (flatten the first two axes), and take one AdamW step (`lr=3e-3`, `weight_decay=1e-3`).
Return the model in eval mode and the list of losses, one per step.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_state_tracker(
    model: nn.Module, make_batch, *, steps: int = 1500, batch_size: int = 64, seq_len: int = 16, seed: int = 0, lr: float = 3e-3
) -> tuple[nn.Module, list[float]]:
    """Train `model` on fresh random batches, supervising every position. Returns the eval-mode model and one loss per step."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    optimizer = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    losses: list[float] = []
    model.train()
    for step in range(steps):
        batch = make_batch(batch_size, seq_len, seed + step)
        logits = model(batch.tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.states.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), losses
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_state_tracker(train_state_tracker, allow_negative_eigenvalues, TinyMambaStateClassifier, generate_parity_task)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`F.cross_entropy(logits.flatten(0, 1), batch.states.flatten())` scores every position at once. Call `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()` in that order, and finish with `model.eval()`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we'll train each model for 1,500 steps on each task. On which tasks do you expect each model's training loss to reach about zero? Parity is the one to think hard about: which of the three models has a state that can flip back and forth?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TASKS = {
    "bracket depth": (lambda batch, seq_len, seed: generate_bracket_depth_task(batch, seq_len, max_depth=3, seed=seed), 4),
    "parity": (lambda batch, seq_len, seed: generate_parity_task(batch, seq_len, seed=seed), 2),
}
MODEL_KINDS = ["Mamba", "Mamba, negative eigenvalues", "Transformer"]
SEEDS = (0, 1, 2)
TRAIN_LENGTH = 16


def make_model(kind: str, num_states: int, seed: int) -> nn.Module:
    """A freshly initialised model of one of the three kinds."""
    t.manual_seed(seed)
    if kind == "Transformer":
        return TinyTransformerClassifier(num_states)
    model = TinyMambaStateClassifier(num_states)
    return allow_negative_eigenvalues(model) if kind == "Mamba, negative eigenvalues" else model


def shuffled_labels(make_batch):
    """The same task with the answers shuffled across positions and sequences, so that no rule exists."""

    def shuffled(batch: int, seq_len: int, seed: int) -> StateTrackingBatch:
        real = make_batch(batch, seq_len, seed)
        order = t.randperm(real.states.numel(), generator=t.Generator().manual_seed(10_000 + seed))
        return StateTrackingBatch(real.tokens, real.states.flatten()[order].view_as(real.states), real.task, real.vocab)

    return shuffled


counts = {kind: sum(p.numel() for p in make_model(kind, 4, 0).parameters()) for kind in MODEL_KINDS}
print("parameters (4 states):", counts)

trained: dict[str, dict[str, list[nn.Module]]] = {task: {kind: [] for kind in MODEL_KINDS} for task in TASKS}
losses: dict[str, dict[str, list[float]]] = {task: {} for task in TASKS}
start = time.time()
for task, (make_batch, num_states) in TASKS.items():
    for kind in MODEL_KINDS:
        for seed in tqdm(SEEDS, desc=f"{task}: {kind}", leave=False):
            model, history = train_state_tracker(make_model(kind, num_states, seed), make_batch, seed=seed)
            trained[task][kind].append(model)
            if seed == 0:
                losses[task][kind] = history
print(f"trained {len(TASKS) * len(MODEL_KINDS) * len(SEEDS)} models in {time.time() - start:.0f} s")
for task in TASKS:
    print(f"{task}: loss at step 1 -> step 1500, seed 0:", {kind: f"{losses[task][kind][0]:.2f} -> {losses[task][kind][-1]:.3f}" for kind in MODEL_KINDS})
utils.plot_training_losses({f"{kind}": losses["parity"][kind] for kind in MODEL_KINDS}, "Parity: training loss (seed 0)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/training_losses.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">parameters (4 states): {'Mamba': 8804, 'Mamba, negative eigenvalues': 8804, 'Transformer': 9940}
trained 18 models in 120 s
bracket depth: loss at step 1 -&gt; step 1500, seed 0: {'Mamba': '1.48 -&gt; 0.000', 'Mamba, negative eigenvalues': '1.47 -&gt; 0.000', 'Transformer': '1.51 -&gt; 0.000'}
parity: loss at step 1 -&gt; step 1500, seed 0: {'Mamba': '0.76 -&gt; 0.383', 'Mamba, negative eigenvalues': '0.76 -&gt; 0.000', 'Transformer': '0.75 -&gt; 0.080'}</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

On bracket depth all three models reach a training loss of about zero (printed above as 0.000). On parity, only the negative-eigenvalue Mamba does: its loss falls from 0.76 to 0.000 after a sudden drop around step 200, in the plot.
The plain Mamba stays at 0.383, close to its starting point of 0.76 for a coin flip (log 2 is 0.69), and the Transformer reaches 0.080 after a slow descent with spikes.
So the plain Mamba and the Transformer don't just fail to extend parity; at least in seed 0 they haven't fitted it at length 16 in 1,500 steps. We use the same recipe for all three, so that is a result about this recipe, not a proof that they can't learn it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Parity and bracket depth are state-tracking tasks with an exact answer at every token, so every claim later is checked against a known state.
- A transition in (0, 1) can only shrink a state; `2a - 1` lets it reach -1 and flip sign, which is what parity needs.
- The three models have about the same size (8,804, 8,804 and 9,940 parameters for four states) and see the same data. On bracket depth all three drive their training loss to about zero within 1,500 steps.
  On parity only the negative-eigenvalue Mamba does (0.000, against 0.383 for the plain Mamba and 0.080 for the Transformer, seed 0).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Accuracy Against Test Length
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does it keep working on sequences it hasn't seen the length of?

Each model has been trained at length 16 only. A model that has learnt the *rule* should be as good at length 64 as at length 16; a model that has learnt 16-token patterns should fall apart.
We measure accuracy at every position, then average, at lengths from 16 to 96. Every length is scored on fresh sequences the models never trained on.

We draw two things on the same axes as the models. The **majority class** is what you get by always answering the commonest state: it is the level below which a model has learnt nothing.
The **shuffled-label control** is a Mamba trained exactly as the others but on answers shuffled across positions and sequences, so there is no rule to find; it should sit at the majority level, and if it didn't, the training or the scoring would be giving answers away.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - accuracy at every position

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `position_accuracy(model, make_batch, seq_len, ...)`: generate a batch of `batch_size` sequences with `make_batch(batch_size, seq_len, seed)`, run the model with no gradients, and return a tensor of shape `(seq_len,)` whose entry $i$ is the fraction of sequences for which the model's top prediction at position $i$ is the exact state.
Averaging this over positions gives the accuracy at that length.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def position_accuracy(model: nn.Module, make_batch, seq_len: int, *, batch_size: int = 256, seed: int = 1000) -> Float[Tensor, "seq"]:
    """Fraction of sequences with the right state at each position, on a fresh batch of length `seq_len`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch = make_batch(batch_size, seq_len, seed)
    with t.no_grad():
        predictions = model(batch.tokens).argmax(dim=-1)
    return predictions.eq(batch.states).float().mean(dim=0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_position_accuracy(position_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`model(batch.tokens).argmax(dim=-1)` has shape `(batch, seq)`; compare it with `batch.states` and average over the batch axis (`dim=0`), not over positions.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** in the figure below, at which test length does each model's accuracy first fall to within 0.1 of the majority-class level, on each task? Is there a model that stays well above it at length 96 on both tasks?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LENGTHS = (16, 24, 32, 64, 96)


def majority_accuracy(make_batch, seq_len: int, seed: int = 1000) -> float:
    """Accuracy of always answering the commonest state, on the same batch the models are scored on."""
    states = make_batch(256, seq_len, seed).states
    return float(t.bincount(states.flatten()).max() / states.numel())


def length_accuracy(model: nn.Module, make_batch, seq_len: int) -> float:
    return float(position_accuracy(model, make_batch, seq_len, seed=1000 + seq_len).mean())


by_length = {
    task: {kind: {n: [length_accuracy(m, TASKS[task][0], n) for m in trained[task][kind]] for n in LENGTHS} for kind in MODEL_KINDS}
    for task in TASKS
}
baselines = {task: {n: majority_accuracy(TASKS[task][0], n) for n in LENGTHS} for task in TASKS}
controls = {}
for task, (make_batch, num_states) in TASKS.items():
    control, _ = train_state_tracker(make_model("Mamba", num_states, 0), shuffled_labels(make_batch), seed=0)
    controls[task] = {n: length_accuracy(control, make_batch, n) for n in LENGTHS}

print(f"{'task':<14}{'model':<30}" + "".join(f"{n:>8}" for n in LENGTHS) + "   (mean over 3 seeds)")
for task in TASKS:
    for kind in MODEL_KINDS:
        print(f"{task:<14}{kind:<30}" + "".join(f"{np.mean(by_length[task][kind][n]):>8.3f}" for n in LENGTHS))
    print(f"{task:<14}{'majority class':<30}" + "".join(f"{baselines[task][n]:>8.3f}" for n in LENGTHS))
    print(f"{task:<14}{'Mamba, shuffled labels':<30}" + "".join(f"{controls[task][n]:>8.3f}" for n in LENGTHS))
utils.plot_length_accuracy(by_length, baselines, controls, TRAIN_LENGTH)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/accuracy_by_length.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">task          model                               16      24      32      64      96   (mean over 3 seeds)
bracket depth Mamba                            1.000   1.000   0.994   0.944   0.912
bracket depth Mamba, negative eigenvalues      1.000   1.000   0.999   0.967   0.933
bracket depth Transformer                      1.000   0.847   0.706   0.446   0.350
bracket depth majority class                   0.365   0.358   0.353   0.348   0.343
bracket depth Mamba, shuffled labels           0.364   0.366   0.348   0.341   0.337
parity        Mamba                            0.747   0.674   0.623   0.563   0.543
parity        Mamba, negative eigenvalues      1.000   1.000   0.999   0.993   0.988
parity        Transformer                      0.858   0.747   0.679   0.590   0.561
parity        majority class                   0.504   0.503   0.500   0.501   0.504
parity        Mamba, shuffled labels           0.531   0.515   0.504   0.502   0.505</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**Parity (right panel).** The negative-eigenvalue Mamba stays at 1.000 up to length 32 and is at 0.993 at 64 and 0.988 at 96.
The plain Mamba and the Transformer are not solving the task even at length 16 (0.747 and 0.858, means over three seeds; the Transformer's band is wide because its seeds differ), and they fall to 0.543 and 0.561 at length 96.
The shuffled-label control is at the majority level (0.502 to 0.531), so the lines above it are real signal, not an artefact of scoring.

**Bracket depth (left panel).** All three models are at 1.000 at length 16, so the interesting thing is what happens beyond it. The Transformer falls quickly: 0.847 at length 24, 0.706 at 32, 0.446 at 64 and 0.350 at 96, which is the majority level (0.343).
The two Mambas fall slowly: 0.912 and 0.933 at length 96.
The negative-eigenvalue Mamba is a little higher at lengths 64 and 96, but its band overlaps the plain Mamba's, so three seeds don't show a difference between the two on this task.

**What the figure doesn't say.** It says which model works, not why. The account of Part 1 (a transition in (0, 1) can't flip a state) fits parity, where the plain Mamba fails and the negative one doesn't.
It doesn't explain why the Transformer fails brackets beyond length 16 while a recurrent model keeps going.
One guess is that a state updated one token at a time carries over to longer sequences, while attention learnt over 16 positions has to extend to positions it never saw. We haven't tested it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- On parity, the negative-eigenvalue Mamba is the only model that works at all: 1.000 at length 16 and 0.988 at length 96. The plain Mamba and the Transformer are near the majority class at length 96.
- On bracket depth, the two Mambas hold up (0.912 and 0.933 at length 96, with a wide spread over seeds) and the Transformer falls to the majority class (0.350 against 0.343). Which architecture tracks state better depends on the task.
- The shuffled-label control sits at the majority level on both tasks, as it should.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Decode the Recurrent State
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reading the depth out of the cache

For the rest of the lesson we study one model: the plain Mamba trained on bracket depth (seed 0), the one that kept the task at length 96.
A Mamba block carries two things between tokens at inference time: a short convolutional history, and the **recurrent state** $h_t$ (shape `d_inner × d_state`, here 64 × 8 = 512 numbers).
We unroll the model one token at a time, save $h_t$ after every token, and ask whether the depth can be read off $h_t$ alone, never seeing the tokens.

The reader is a **linear probe**: a linear map from the 512 numbers to the four depths, fitted in closed form (ridge regression onto one-hot depths, on standardised features).
We fit it on length-16 sequences and score it on held-out length-16 sequences, then on length-32 sequences, and especially on their second half (positions 16 to 31), where the model is furthest from its training.
The **shuffled-label** probe has the same features and class counts with the answers permuted, so it shows what a probe can do when no relationship exists.

Go deeper: [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds ridge probes and says what a probe does and doesn't prove.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - collect the recurrent state

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Write `collect_recurrent_states(model, tokens)`. Feed the tokens one at a time:
`model.backbone(tokens[:, i : i + 1], states=cache, use_cache=True)` returns `(hidden, cache)`, where `cache` is a tuple with one entry per layer, and `cache[0].ssm_state` has shape `(batch, d_inner, d_state)`.
Return the logits you get by applying `model.head` to each step's hidden state (concatenated over positions, as if you'd run the whole sequence) and the flattened first-layer state after each token, shape `(batch, seq, d_inner * d_state)`.
The test checks that the cached logits equal a full forward pass, which is how you know the cache is the same thing the model uses.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.inference_mode()
def collect_recurrent_states(model: TinyMambaStateClassifier, tokens: Int[Tensor, "batch seq"]) -> tuple[Tensor, Tensor]:
    """Run cached one-token steps. Returns the logits (batch, seq, num_states) and the flattened SSM states (batch, seq, d_inner * d_state)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    cache = None
    logits_by_position: list[Tensor] = []
    states_by_position: list[Tensor] = []
    for position in range(tokens.shape[1]):
        hidden, cache = model.backbone(tokens[:, position : position + 1], states=cache, use_cache=True)
        logits_by_position.append(model.head(hidden))
        states_by_position.append(cache[0].ssm_state.flatten(start_dim=1))
    return t.cat(logits_by_position, dim=1), t.stack(states_by_position, dim=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_collect_recurrent_states_matches_full_forward(collect_recurrent_states)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Start with `cache = None`; after each step `cache` is the one to pass to the next. Collect `model.head(hidden)` (shape `(batch, 1, num_states)`) and `cache[0].ssm_state.flatten(start_dim=1)` in lists, then `t.cat(..., dim=1)` the logits and `t.stack(..., dim=1)` the states.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - fit a ridge probe

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Write `fit_state_probe(states, labels, ridge=1e-2, shuffle_labels=False, seed=0)` and `state_probe_accuracy(states, labels, probe, mask=None)`. `states` has shape `(..., features)` and `labels` the matching shape `(...)`.

1. Flatten to `x` of shape `(N, features)` and `y` of shape `(N,)`. If `shuffle_labels`, permute `y` with a generator seeded by `seed`.
2. Standardise each feature with its mean and standard deviation (`clamp_min(1e-4)` on the deviation).
3. Solve ridge regression onto the one-hot labels: append a column of ones for the bias, and solve $(X^\top X + \lambda P)\,W = X^\top Y$, where $P$ is the identity with a 0 for the bias entry.
4. Return a `StateProbe` holding `mean`, `scale`, `weight` and `bias`.

The accuracy is the fraction of positions where the probe's highest score is the label, optionally only where `mask` is `True`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass(frozen=True)
class StateProbe:
    """A standardised linear probe over flattened recurrent states."""

    mean: Tensor
    scale: Tensor
    weight: Tensor
    bias: Tensor


def fit_state_probe(
    states: Float[Tensor, "... features"], labels: Int[Tensor, "..."], *, ridge: float = 1e-2, shuffle_labels: bool = False, seed: int = 0
) -> StateProbe:
    """Closed-form ridge probe from states to one-hot labels, on standardised features."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x = states.flatten(0, -2).float()
    y = labels.flatten().long()
    if shuffle_labels:
        y = y[t.randperm(y.numel(), generator=t.Generator().manual_seed(seed))]
    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-4)
    design = t.cat([(x - mean) / scale, t.ones(x.shape[0], 1)], dim=-1)
    targets = F.one_hot(y, num_classes=int(labels.max()) + 1).float()
    penalty = t.eye(design.shape[-1])
    penalty[-1, -1] = 0.0
    solution = t.linalg.solve(design.T @ design + ridge * penalty, design.T @ targets)
    return StateProbe(mean=mean, scale=scale, weight=solution[:-1], bias=solution[-1])
    # END SOLUTION


def state_probe_accuracy(states: Tensor, labels: Tensor, probe: StateProbe, mask: Tensor | None = None) -> float:
    """Fraction of positions (optionally only those where `mask` is True) at which the probe's top score is the label."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = ((states.float() - probe.mean) / probe.scale) @ probe.weight + probe.bias
    predictions = scores.argmax(dim=-1)
    if mask is not None:
        predictions, labels = predictions[mask], labels[mask]
    return float(predictions.eq(labels).float().mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_state_probe_recovers_exact_control(fit_state_probe, state_probe_accuracy)
    tests.test_shuffled_probe_is_at_chance(fit_state_probe, state_probe_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.linalg.solve(design.T @ design + ridge * penalty, design.T @ targets)` gives the weights with the bias as the last row. Scoring is `((states - mean) / scale) @ weight + bias`. Compute the labels' number of classes as `labels.max() + 1` from the labels you were given, before shuffling.
</details>

<details>
<summary>Help - the exact-control test fails</summary>

The test gives your probe features that are the one-hot labels themselves, which a linear map can decode perfectly. If you score under 1.0, check the standardisation (a constant feature has deviation 0, hence the clamp) and that the bias column isn't penalised.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the probe is fitted on length-16 sequences. What will it score on held-out length-16 sequences, on the second half of length-32 sequences, and with shuffled labels, compared with the majority class (about 0.35)?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

model = trained["bracket depth"]["Mamba"][0]
make_bracket = TASKS["bracket depth"][0]
probe_train = make_bracket(96, 16, 4000)
probe_id = make_bracket(96, 16, 4001)
probe_ood = make_bracket(96, 32, 4002)

_, train_states = collect_recurrent_states(model, probe_train.tokens)
_, id_states = collect_recurrent_states(model, probe_id.tokens)
_, ood_states = collect_recurrent_states(model, probe_ood.tokens)

state_probe = fit_state_probe(train_states, probe_train.states)
shuffled_probe = fit_state_probe(train_states, probe_train.states, shuffle_labels=True, seed=77)
late = t.zeros_like(probe_ood.states, dtype=t.bool)
late[:, 16:] = True
probe_metrics = {
    "held-out\nlength 16": state_probe_accuracy(id_states, probe_id.states, state_probe),
    "length 32,\nall positions": state_probe_accuracy(ood_states, probe_ood.states, state_probe),
    "length 32,\npositions 16-31": state_probe_accuracy(ood_states, probe_ood.states, state_probe, late),
    "shuffled labels,\nlength 32": state_probe_accuracy(ood_states, probe_ood.states, shuffled_probe),
}
majority_depth = majority_accuracy(make_bracket, 32)
for name, value in probe_metrics.items():
    print(f"{name.replace(chr(10), ' '):<34}{value:.3f}")
print(f"{'majority class':<34}{majority_depth:.3f}")
utils.plot_probe_bars(probe_metrics, majority_depth)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/probe_bars.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">held-out length 16                0.943
length 32, all positions          0.854
length 32, positions 16-31        0.759
shuffled labels, length 32        0.295
majority class                    0.353</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The depth can be read from the 512-number recurrent state with a linear map: 0.943 on held-out length-16 sequences, against 0.295 for the same probe fitted to shuffled labels and 0.353 for always guessing the commonest depth.
(The shuffled probe is *below* the majority class because it has learnt a pattern that isn't there.)
Far from the training length the probe is worse: 0.854 over all of length 32 and 0.759 on positions 16 to 31. Yet the model itself is nearly perfect there (0.994 at length 32 in Part 2, mean over seeds).
So the information is still in the state, and the probe, fitted on length-16 states, no longer reads it as well; or the state has drifted away from where the probe expects it. The quiz asks what happens if the probe is fitted on longer sequences.

A probe shows that the depth is *linearly readable*. It doesn't show that the model uses that direction. That is what the next part tests.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Unrolling the Mamba one token at a time gives the recurrent state at every position, and the cached logits equal a full forward pass.
- A linear probe on that state reads the depth at 0.943 on held-out length-16 sequences and 0.759 on positions 16 to 31 of length-32 ones, against 0.295 for shuffled labels.
- The drop beyond the training length, while the model's own accuracy stays near 0.99, says the probe's reading, not only the state, is length-specific.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Transplant the State
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the future follow the state?

A probe shows that the depth is *in* the state. It doesn't show that the model *uses* it.
For that we intervene: take a source sequence and a donor sequence with different depths at one position, copy the donor's recurrent state into the source's cache, run the source's own future, and see whose future the model produces.

To make the comparison fair, the two sequences share their last two tokens before the edit (the convolution has width 3, so its history is then identical) and every token after it. Only the recurrent state differs, so any change in the future is caused by it.
The control is an edit of the **same size** in a **random direction**: add a random vector to the source's state, scaled to have exactly the norm of `donor_state - source_state`.
If the future followed any perturbation of that size, the transplant would be nothing special.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - edit the cache

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

The cache after a prefix is a tuple with one `MambaInferenceState(conv_state, ssm_state)` per layer; ours has one layer. Write three functions:

- `cache_after_position(model, tokens, position)`: feed the tokens `0..position` one at a time (as in `collect_recurrent_states`) and return the final cache.
- `transplant_ssm_state(source_cache, donor_cache)`: a new one-layer cache with the **donor's** `ssm_state` and the **source's** `conv_state`.
- `matched_random_state_edit(source_cache, donor_cache, seed)`: a new cache whose `ssm_state` is the source's plus a random vector rescaled to the norm of `donor_ssm_state - source_ssm_state` (draw it with `t.randn` from a generator seeded with `seed`), with the source's `conv_state`.

Build new state objects with `type(source_cache[0])(conv_state=..., ssm_state=...)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.inference_mode()
def cache_after_position(model: TinyMambaStateClassifier, tokens: Int[Tensor, "batch seq"], position: int):
    """The recurrent cache after consuming tokens 0..position, one at a time."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    cache = None
    for index in range(position + 1):
        _, cache = model.backbone(tokens[:, index : index + 1], states=cache, use_cache=True)
    return cache
    # END SOLUTION


def transplant_ssm_state(source_cache, donor_cache):
    """The source's cache with its recurrent state replaced by the donor's (convolution history kept)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    state_type = type(source_cache[0])
    return (state_type(conv_state=source_cache[0].conv_state, ssm_state=donor_cache[0].ssm_state),)
    # END SOLUTION


def matched_random_state_edit(source_cache, donor_cache, *, seed: int = 0):
    """The source's cache with a random edit of exactly the norm of the transplant's edit."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    source = source_cache[0]
    target_norm = (donor_cache[0].ssm_state - source.ssm_state).norm()
    noise = t.randn(source.ssm_state.shape, generator=t.Generator().manual_seed(seed))
    edit = noise / noise.norm().clamp_min(1e-8) * target_norm
    return (type(source)(conv_state=source.conv_state, ssm_state=source.ssm_state + edit),)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cache_edits(cache_after_position, transplant_ssm_state, matched_random_state_edit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A transplant is one line once you have `state_type = type(source_cache[0])`. For the random edit, `noise / noise.norm() * (donor_state - source_state).norm()` has exactly the right size, and adding it to `source.ssm_state` leaves the direction random.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - continue from an edited cache and score it

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Write `continue_from_cache(model, suffix_tokens, cache)`, which feeds the suffix one token at a time starting from `cache` and returns the logits for each suffix token, shape `(batch, suffix, num_states)`.

Then write `run_state_transplant(model, source_tokens, donor_tokens, edit_position, random_seed=0)`.
It returns a dict with, for each of **source** (the unedited source run), **targeted** (the transplant) and **random** (the matched random edit), the logits on the suffix and the **match**: the fraction of suffix positions where the top prediction equals the *donor's* exact depth.
We've written `make_matched_state_pair()` for you: it returns a source, a donor and the edit position `5`, with equal suffixes and equal last two tokens before the edit, but different depths at position 5.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_matched_state_pair() -> tuple[Tensor, Tensor, int]:
    """A source and a donor whose depths differ at position 5 but whose last two tokens and whole suffix agree."""
    source = t.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    donor = t.tensor([[1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    return source, donor, 5


@t.inference_mode()
def continue_from_cache(model: TinyMambaStateClassifier, suffix_tokens: Int[Tensor, "batch suffix"], cache) -> Float[Tensor, "batch suffix num_states"]:
    """Feed `suffix_tokens` one at a time from `cache` and return one logit vector per token."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    outputs = []
    for position in range(suffix_tokens.shape[1]):
        hidden, cache = model.backbone(suffix_tokens[:, position : position + 1], states=cache, use_cache=True)
        outputs.append(model.head(hidden))
    return t.cat(outputs, dim=1)
    # END SOLUTION


@t.inference_mode()
def run_state_transplant(
    model: TinyMambaStateClassifier, source_tokens: Tensor, donor_tokens: Tensor, edit_position: int, *, random_seed: int = 0
) -> dict[str, Tensor | float]:
    """Run the source, the source with the donor's state, and the source with a matched random edit; score each against the donor's depth."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    source_cache = cache_after_position(model, source_tokens, edit_position)
    donor_cache = cache_after_position(model, donor_tokens, edit_position)
    suffix = source_tokens[:, edit_position + 1 :]
    caches = {
        "source": source_cache,
        "targeted": transplant_ssm_state(source_cache, donor_cache),
        "random": matched_random_state_edit(source_cache, donor_cache, seed=random_seed),
    }
    donor_depth = t.where(donor_tokens.bool(), 1, -1).cumsum(dim=-1)[:, edit_position + 1 :]
    result: dict[str, Tensor | float] = {"donor_depth": donor_depth}
    for name, cache in caches.items():
        logits = continue_from_cache(model, suffix, cache)
        result[f"{name}_logits"] = logits
        result[f"{name}_match"] = float(logits.argmax(dim=-1).eq(donor_depth).float().mean())
    result["donor_logits"] = model(donor_tokens)[:, edit_position + 1 :]
    return result
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_continue_from_cache(continue_from_cache)
    tests.test_state_transplant_matches_donor_dynamics(run_state_transplant, make_matched_state_pair)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The donor's exact depth after position `edit_position` is `t.where(donor_tokens.bool(), 1, -1).cumsum(-1)[:, edit_position + 1 :]` (the donor never hits the depth cap here). `continue_from_cache` is the loop of `collect_recurrent_states` starting from a given cache instead of `None`.
</details>

<details>
<summary>Help - the targeted run doesn't match the donor's logits</summary>

With equal convolution history and equal suffix, copying the donor's recurrent state makes the whole cache equal to the donor's, so the next logits must be equal to the donor's.
If they aren't, the source's `conv_state` or the wrong cache is being used, or the suffix isn't the one after `edit_position`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we compare the donor's exact future depth with the model's predictions after (a) no edit, (b) the donor's state copied in, (c) a random edit of the same norm. What fraction of the suffix does each get right?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

source_tokens, donor_tokens, edit_position = make_matched_state_pair()
transplant = run_state_transplant(model, source_tokens, donor_tokens, edit_position)
for name in ("source", "targeted", "random"):
    print(f"{name:<9} donor-future match: {transplant[f'{name}_match']:.3f}")
untrained = run_state_transplant(TinyMambaStateClassifier(4).eval(), source_tokens, donor_tokens, edit_position)
print(f"untrained Mamba, targeted transplant: {untrained['targeted_match']:.3f}  (exact logits match: {t.allclose(untrained['targeted_logits'], untrained['donor_logits'], atol=1e-5)})")
utils.plot_transplant(
    transplant["donor_depth"][0],
    {name: transplant[f"{name}_logits"].argmax(dim=-1)[0] for name in ("source", "targeted", "random")},
    {name: transplant[f"{name}_match"] for name in ("source", "targeted", "random")},
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transplant.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">source    donor-future match: 0.000
targeted  donor-future match: 1.000
random    donor-future match: 0.000
untrained Mamba, targeted transplant: 0.500  (exact logits match: True)</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The source and donor have different depths after the edit (0 or 1 for the source, 2 or 3 for the donor in the figure), so the source's own continuation has a donor match of 0.000.
Copying the donor's recurrent state into the source's cache makes the model's predictions *exactly* the donor's (match 1.000). The random edit has the same norm as the transplant's and gives 0.000: the model doesn't follow any edit of that size, only this one.

**Why 1.000 isn't a measure of learning.** Once the recurrent state and the convolution history equal the donor's, every later logit is a deterministic function of them and of the shared suffix, so the logits equal the donor's whatever the model has learnt.
The last line of the output shows it: an untrained Mamba reproduces the donor's logits exactly too (its match, 0.500, is only about whether those logits are right).
What the trained model adds is that the donor's logits are the right depths. So the transplant shows that the recurrent state *suffices* to carry the future; the probe in Part 3 is what shows that training put the depth there.

The transplant copies the whole 512-number state. It doesn't identify which numbers matter, and a different pair could give a different match.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - where does a model start to fail?

Pick a model, a test length and a seed, and find the first position at which its accuracy falls below 0.8. Try the Transformer at length 48, then the Mamba, then change `PLAY_LENGTH` to 128 for the Mamba, then switch to parity. Compare with where each model's figure line fell off in Part 2.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_TASK = "bracket depth"  # or "parity"
PLAY_KIND = "Transformer"  # or one of the Mamba kinds
PLAY_LENGTH = 48
PLAY_SEED = 3100

play = position_accuracy(trained[PLAY_TASK][PLAY_KIND][0], TASKS[PLAY_TASK][0], PLAY_LENGTH, seed=PLAY_SEED)
below = (play < 0.8).nonzero().flatten()
print(f"{PLAY_KIND}, {PLAY_TASK}, length {PLAY_LENGTH}: accuracy {float(play.mean()):.3f}; first position below 0.8: {int(below[0]) if len(below) else None}")
utils.plot_first_below(play, 0.8, f"{PLAY_KIND} on {PLAY_TASK}, length {PLAY_LENGTH}: accuracy by position")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/play.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Transformer, bracket depth, length 48: accuracy 0.581; first position below 0.8: 17</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

The Transformer on brackets at length 48 is right on 0.581 of positions, and its accuracy first falls below 0.8 at position 17: the first position past the length it trained on is the first one it gets wrong.
Try the plain Mamba, which stays above 0.8 over the whole 48 positions, then length 128 for it. Then switch the task to parity and see where each model's line crosses 0.8.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- A transplant of the donor's recurrent state, with the same convolution history and suffix, makes the trained Mamba continue the donor's depths (match 1.000); the source's own run (0.000) and a random edit of the same norm (0.000) don't.
- That the transplant works is guaranteed by the construction (it holds for an untrained Mamba too), so it shows the state is sufficient to carry the future, not that training put the depth there.
- Where a model starts to fail depends on the model and the task: the Transformer's bracket accuracy first falls below 0.8 at position 17 of a length-48 sequence.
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
You've trained three kinds of tiny model on two tasks, read a recurrent state with a probe and edited it with a transplant. We ran five more experiments, changing one thing each time, and we haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one. A ranking gives one point for every pair of runs you put in the right order. Write `=` when you think two runs land within 0.1 of each other.
The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The measure.** Every question is about **accuracy over all positions** of sequences of one length, on fresh sequences, as in Part 2. Seeds are the ones of the lesson (0, 1, 2); "your run" means seed 0, and a number averaged over seeds says so.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. The plain Mamba, a little further &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** You trained the plain Mamba on bracket depth at length 16 (seed 0) and measured it at lengths up to 96.

**This question changes.** You test your seed-0 Mamba at length 48, a length that wasn't in the figure.

```diff
- length_accuracy(trained["bracket depth"]["Mamba"][0], make_bracket, 16)
+ length_accuracy(trained["bracket depth"]["Mamba"][0], make_bracket, 48)
```

The accuracy is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.8 | 0.8 to 0.9 | 0.9 to 0.97 | 0.97 or more |

## Q2. Parity at an unseen length &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**This question changes.** You compare the three models, averaged over seeds 0, 1 and 2, on **parity** at length 48. The figure showed 32 and 64.

```diff
- length_accuracy(model, make_parity, 32)
+ length_accuracy(model, make_parity, 48)   # A: Mamba   B: Mamba, negative eigenvalues   C: Transformer
```

**Rank A, B and C** by accuracy, lowest first, for example `A < B = C`. Use `=` for runs within 0.1 of each other.

## Q3. A deeper nesting &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** The bracket task had a maximum depth of 3, so the state had four values.

**This question changes.** You train the plain Mamba with a maximum depth of 4 (five values) and test it at length 64, averaged over seeds 0, 1 and 2.

```diff
- TASKS["bracket depth"] = (generate_bracket_depth_task(..., max_depth=3), 4)
+ TASKS["bracket depth"] = (generate_bracket_depth_task(..., max_depth=4), 5)
```

The accuracy at length 64 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.7 | 0.7 to 0.95 | 0.95 to 0.99 | 0.99 or more |

## Q4. A probe fitted on the long sequences &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** You fitted the probe on states from length-16 sequences, and it fell at the end of length-32 ones.

**This question changes.** You fit the probe on length-32 sequences instead (all 32 positions), and score it on **held-out** length-32 sequences, on positions 16 to 31.

```diff
- probe_train = make_bracket(96, 16, 4000)
+ probe_train = make_bracket(96, 32, 4000)
```

The probe's accuracy on positions 16 to 31 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.75 | 0.75 to 0.9 | 0.9 to 0.97 | 0.97 or more |

## Q5. Parity, much further &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 points

**From the lesson.** The negative-eigenvalue Mamba, trained at length 16, scored 0.988 on parity at length 96, six times its training length, with accuracy falling slowly as the length grew.

**This question changes.** You test it at length 256, sixteen times the training length, averaged over seeds 0, 1 and 2.

```diff
- length_accuracy(model, make_parity, 96)
+ length_accuracy(model, make_parity, 256)   # the negative-eigenvalue Mamba
```

The accuracy at length 256 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.8 | 0.8 to 0.9 | 0.9 to 0.99 | 0.99 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # e.g. "A < B = C"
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
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("e", points=3),
        "Q2": Ranking("A = C < B"),
        "Q3": Interval("c", points=4),
        "Q4": Interval("c", points=5),
        "Q5": Interval("d", points=2),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: the plain Mamba, a little further</summary>

| run | accuracy at length 48, bracket depth |
| --- | --- |
| seed-0 Mamba (your run) | 0.997 |

**Answer: e.** At length 48, three times the training length, the seed-0 Mamba is right on 0.997 of positions.

**The mental model.** Part 2's figure had the plain Mamba at 0.994 (mean over seeds) at length 32 and 0.944 at 64, so 48 sits between them, close to the top. The recurrent state moves one step per token, and the same update is applied at every position.

If you chose d or lower, you expected the fall of the Transformer's line rather than the Mamba's.
</details>

<details>
<summary>Reveal - Q2: parity at an unseen length</summary>

| model | parity at length 48, mean over seeds 0, 1, 2 |
| --- | --- |
| A: Mamba | 0.587 |
| B: Mamba, negative eigenvalues | 0.995 |
| C: Transformer | 0.621 |

**Answer: `A = C < B`.** A and C are 0.034 apart, within the tolerance of 0.1; B is about 0.4 above both.

**The mental model.** The parity panel of Part 2's figure: the negative-eigenvalue Mamba stays at 1.000 up to 32 and at 0.993 at 64, and the other two fall towards the majority level (0.5) as the length grows. At 48 they sit between their values at 32 and 64.

If you wrote `A < C`, you were following the Transformer's higher mean at length 16 (0.858 against 0.747), which has mostly gone by 48. If you put the Transformer above the negative Mamba, you gave it credit for fitting parity at length 16 in some seeds.
</details>

<details>
<summary>Reveal - Q3: a deeper nesting</summary>

| run | accuracy at length 64, seeds 0, 1, 2 | mean |
| --- | --- | --- |
| max depth 3 (your run) | | 0.944 |
| max depth 4 | 0.792, 0.870, 0.888 | 0.850 |

**Answer: c.** With five states instead of four, the plain Mamba is at 0.850 on average at length 64 (0.792 to 0.888 across seeds), about 0.09 below the depth-3 task.

**The mental model.** The model has to keep one more value apart, and a state that is slightly off is more likely to land on a wrong one. The figure told you the Mamba degrades slowly with length; this says that a harder version of the task makes the same decline cost more. We haven't looked at why.

If you chose d or e, you expected the Mamba's slow decline to be unaffected by a deeper task. If you chose b or lower, you expected it to collapse like the Transformer.
</details>

<details>
<summary>Reveal - Q4: a probe fitted on the long sequences</summary>

| probe | fitted on | accuracy on positions 16 to 31 of held-out length-32 sequences |
| --- | --- | --- |
| your probe | length 16 | 0.759 |
| this probe | length 32 | 0.816 |

**Answer: c.** Fitted on length 32, the probe reads the late positions at 0.816: better than 0.759, but well short of the model's own 0.99.

**The mental model.** A probe is as good as the states it saw. Fitting on length-32 states lets it learn the part of the code that has moved beyond position 16.
It helps by 0.06 and no more, so the state isn't a clean four-way code even where the probe is trained to find one: a linear reading of the 512 numbers is a weaker reader of the depth than the rest of the model.

If you chose d or e, you assumed the information in the state was a linear code and the earlier probe was just under-trained. If you chose b or lower, you expected the extra training data not to help at all.
</details>

<details>
<summary>Reveal - Q5: parity, much further</summary>

| model | seeds 0, 1, 2 | mean |
| --- | --- | --- |
| negative-eigenvalue Mamba at length 256 | 0.935, 0.927, 0.979 | 0.947 |

**Answer: d.** At sixteen times the training length the negative-eigenvalue Mamba is right on 0.947 of positions, with all three seeds between 0.927 and 0.979.

**The mental model.** The model solves parity by flipping a state, and any small deviation of the transition from exactly -1 compounds with length, so we'd expect the accuracy to decay slowly, as the right panel of Part 2's figure already showed (0.988 at length 96).
We haven't checked that this is the cause of the decay.
It decays, it doesn't vanish: this is not a perfect solution, and a longer test would find where it fails.

If you chose e, you took 1.000 at length 16 to be a guarantee. If you chose c or lower, you expected the decay to be much faster than the figure shows.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **A negative transition is what parity needs** (Q2, Q5): the plain Mamba and the Transformer stay near the majority level at a length they didn't train on, and the negative-eigenvalue Mamba doesn't, even at 16 times the training length. Q5 also shows the cost: it isn't perfect there (0.947).
- **Tracking a state is not one skill** (Q1, Q3): the plain Mamba keeps brackets of depth 3 almost perfectly at length 48, but a deeper bracket task (depth 4) costs it about 0.09 at length 64.
- **A probe's quality depends on where it was fitted** (Q4): fitted on the long sequences it reads the late positions at 0.816, against 0.759 when fitted on length 16, which is still far below the model's own accuracy.

## Try it yourself - reproduce one result

Seeds matter in this lesson, and three is not many. Train the two Mamba kinds on bracket depth again with seeds 3, 4 and 5, and compare them at length 64 with what seeds 0 to 2 gave in Part 2.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

extra = {kind: [train_state_tracker(make_model(kind, 4, seed), TASKS["bracket depth"][0], seed=seed)[0] for seed in (3, 4, 5)] for kind in MODEL_KINDS[:2]}
for kind, models in extra.items():
    scores = [length_accuracy(m, make_bracket, 64) for m in models]
    print(f"{kind:<30} length 64, seeds 3 to 5: {np.round(scores, 3).tolist()}  mean {np.mean(scores):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Mamba                          length 64, seeds 3 to 5: [0.837, 0.764, 0.952]  mean 0.851
Mamba, negative eigenvalues    length 64, seeds 3 to 5: [0.997, 0.98, 0.948]  mean 0.975</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

On seeds 3 to 5 the negative-eigenvalue Mamba is ahead of the plain one at length 64 (mean 0.975 against 0.851), where on seeds 0 to 2 the two were within 0.03 (0.967 against 0.944 at length 64 in Part 2).
The plain Mamba's three seeds range from 0.764 to 0.952. Six seeds don't settle whether the sign helps brackets, but they do say that three weren't enough to tell.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

Every number in the reveals above comes from the next cell. It trains the extra quiz runs (about a minute in all). You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the answers written in the key above are still the ones these runs produce.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e a value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = [0.6, 0.8, 0.9, 0.97]
EDGES_Q3 = [0.5, 0.7, 0.95, 0.99]
EDGES_Q4 = [0.6, 0.75, 0.9, 0.97]
EDGES_Q5 = [0.6, 0.8, 0.9, 0.99]
make_parity = TASKS["parity"][0]
mean_by = lambda task, kind, n: float(np.mean([length_accuracy(m, TASKS[task][0], n) for m in trained[task][kind]]))

q1 = length_accuracy(trained["bracket depth"]["Mamba"][0], make_bracket, 48)
q2 = {name: mean_by("parity", kind, 48) for name, kind in zip("ABC", MODEL_KINDS)}
deeper = lambda batch, seq_len, seed: generate_bracket_depth_task(batch, seq_len, max_depth=4, seed=seed)
q3_models = [train_state_tracker(make_model("Mamba", 5, seed), deeper, seed=seed)[0] for seed in SEEDS]
q3_runs = [length_accuracy(m, deeper, 64) for m in q3_models]
q3 = float(np.mean(q3_runs))
long_probe_batch = make_bracket(96, 32, 4000)
_, long_probe_states = collect_recurrent_states(model, long_probe_batch.tokens)
long_probe = fit_state_probe(long_probe_states, long_probe_batch.states)
q4 = state_probe_accuracy(ood_states, probe_ood.states, long_probe, late)
q5 = mean_by("parity", "Mamba, negative eigenvalues", 256)
q5_runs = [length_accuracy(m, make_parity, 256) for m in trained["parity"]["Mamba, negative eigenvalues"]]

print(f"Q1: seed-0 Mamba, bracket depth, length 48: {q1:.3f}")
print("Q2: parity, length 48, mean over 3 seeds: " + ", ".join(f"{name} {value:.3f}" for name, value in q2.items()))
print(f"Q3: max depth 4, length 64, seeds 0 to 2: {np.round(q3_runs, 3).tolist()}  mean {q3:.3f}")
print(f"Q4: probe fitted on length 32, positions 16-31 of held-out length 32: {q4:.3f}  (fitted on length 16: {list(probe_metrics.values())[2]:.3f})")
print(f"Q5: negative-eigenvalue Mamba, parity, length 256, seeds 0 to 2: {np.round(q5_runs, 3).tolist()}  mean {q5:.3f}")
utils.plot_quiz_runs(
    {"your run\nQ1 (len 48)": q1, "Q2 A\nparity 48": q2["A"], "Q2 B": q2["B"], "Q2 C": q2["C"], "Q3\ndepth 4, len 64": q3,
     "Q4\nprobe on 32": q4, "Q5\nparity, len 256": q5},
    "Accuracy in every quiz run", "accuracy", {"majority, parity": 0.5},
)

# the written key must still be what these runs produce
assert letter(q1, EDGES) == quiz.questions["Q1"].key, "Q1 key has drifted"
ranking = Ranking.from_values(q2, eps=0.1)
assert ranking.grade(quiz.questions["Q2"].key_text)[0] == ranking.out_of, "Q2 key has drifted"
assert letter(q3, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1000">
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
## Hunt the confident errors

An average hides *how* a model fails. A model that is wrong and unsure is guessing; one that is wrong and sure has the wrong rule. We rank a model's wrong predictions by confidence and look at the exact prefixes behind the worst ones.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - find the confident errors

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `find_confident_errors(tokens, labels, logits, k)`. Take the softmax over states, and for every position its highest probability (the confidence) and its prediction.
Keep only positions where the prediction is **wrong**, sort them by confidence (highest first), and return the top `k` as dicts with `sequence`, `position`, `prefix` (the brackets up to and including that position, as a string of `(` and `)`), `true_depth`, `predicted_depth` and `confidence`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def find_confident_errors(tokens: Tensor, labels: Tensor, logits: Tensor, *, k: int = 8) -> list[dict[str, object]]:
    """The k most confident wrong predictions, with the exact prefix behind each."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    confidence, predictions = logits.softmax(dim=-1).max(dim=-1)
    wrong = predictions.ne(labels)
    candidates = wrong.nonzero()
    order = confidence[wrong].argsort(descending=True)[:k]
    records = []
    for index in order:
        sequence, position = (int(i) for i in candidates[int(index)])
        prefix = "".join("(" if int(token) == 1 else ")" for token in tokens[sequence, : position + 1])
        records.append(
            {
                "sequence": sequence,
                "position": position,
                "prefix": prefix,
                "true_depth": int(labels[sequence, position]),
                "predicted_depth": int(predictions[sequence, position]),
                "confidence": float(confidence[sequence, position]),
            }
        )
    return records
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_find_confident_errors_orders_real_mistakes(find_confident_errors)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`confidence, predictions = logits.softmax(-1).max(-1)` gives both at once. `wrong = predictions.ne(labels)` masks to mistakes; `wrong.nonzero()` gives their `(sequence, position)` pairs in the same order as `confidence[wrong]`, so you can sort one and index the other.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

weak = trained["bracket depth"]["Mamba"][1]
hunt = make_bracket(256, 96, 5000)
with t.no_grad():
    hunt_logits = weak(hunt.tokens)
print(f"seed-1 Mamba, bracket depth, length 96: accuracy {float(hunt_logits.argmax(-1).eq(hunt.states).float().mean()):.3f}")
for item in find_confident_errors(hunt.tokens, hunt.states, hunt_logits, k=6):
    print(f"seq={item['sequence']:>3} pos={item['position']:>2} true={item['true_depth']} pred={item['predicted_depth']} confidence={item['confidence']:.3f} ...{item['prefix'][-24:]}")


def binned_error_rate(logits: Tensor, labels: Tensor, *, bin_width: int = 16) -> Tensor:
    """Error rate by true depth (rows) and position bin (columns); NaN where a cell is empty."""
    wrong = logits.argmax(dim=-1).ne(labels)
    bins = (labels.shape[1] + bin_width - 1) // bin_width
    rates = t.full((logits.shape[-1], bins), float("nan"))
    for depth in range(logits.shape[-1]):
        for b in range(bins):
            cell = labels[:, b * bin_width : (b + 1) * bin_width].eq(depth)
            if cell.any():
                rates[depth, b] = wrong[:, b * bin_width : (b + 1) * bin_width][cell].float().mean()
    return rates


utils.plot_error_heatmap(binned_error_rate(hunt_logits, hunt.states), 16)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/error_heatmap.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed-1 Mamba, bracket depth, length 96: accuracy 0.778
seq= 93 pos=53 true=0 pred=1 confidence=1.000 ...()()()()((()())(())())()
seq= 63 pos=43 true=0 pred=1 confidence=1.000 ...(()())()()()(())(())(())
seq= 31 pos=39 true=0 pred=1 confidence=1.000 ...()()))()()()()()(()())()
seq=197 pos=39 true=0 pred=1 confidence=1.000 ...()))()()()()()((()())())
seq= 59 pos=59 true=0 pred=1 confidence=1.000 ...())())()(()(()()())())()
seq=132 pos=49 true=0 pred=1 confidence=1.000 ...)())()()()()()(())()(())</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

We looked at the seed-1 Mamba, the one that did worst at length 64, on length-96 sequences, where it is right on 0.778 of positions.
Its six most confident errors are all the same mistake: it says depth 1 when the true depth is 0, with confidence 1.000, between positions 39 and 59, after long runs of brackets that open and close one at a time.
The heatmap says where the errors are: none at depth 3, at most 0.18 at depth 2, and at depths 0 and 1 a rate that grows with position (at depth 0 from 0.00 in the first 16 positions to 0.92 in the last bin).
That looks like a state that has drifted by one: the model is sure of a depth, and it is off by exactly one. It is a hypothesis about a single seed, not a finding. A narrower test would hold the prefix fixed and vary only the number of bracket pairs since the last visit to depth 0.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

This lesson shows what three tiny models do on two exact tasks at lengths up to 96 (256 in one quiz run) after training at length 16. It doesn't show:

- **That the sign of the eigenvalue is the cause.** The negative-eigenvalue Mamba differs from the plain one by one line and succeeds where it fails, which is evidence.
  But the Transformer also fails parity, for reasons we haven't looked into, and we didn't test other changes to the Mamba (more layers, a larger state, a different initialisation).
- **That Mamba tracks bracket depth better than a Transformer.** Ours had two layers and fixed sinusoidal positions and was trained for 1,500 steps.
  A different Transformer (learned or relative positions, more layers, longer training, training on longer sequences) may extrapolate much better. We didn't try.
- **Anything about pretrained models.** There is no Mamba-3 checkpoint in this lesson, and nothing here tells you whether a pretrained language model tracks parity or bracket depth.
- **A stable seed picture.** Three seeds is few.
  For seeds 3 to 5 (the quiz chapter's Try it) the plain Mamba's bracket accuracy at length 64 is 0.837, 0.764 and 0.952, and the negative-eigenvalue Mamba's is 0.997, 0.980 and 0.948: on those seeds the second is clearly ahead, on seeds 0 to 2 it isn't.
  We don't know which picture is right.
- **That the probe or the transplant is the model's own variable.** The probe is a linear map fitted to one model, and the transplant works for any model by construction. Neither says that the model uses one direction for depth.
- **Harder state.** Parity and depth are tracked by one number. Composing arbitrary permutations of five objects is not, and is the standard hard case; see the questions below.

## Questions to try

1. **A harder task: the group S5.** Each token is one of the 120 permutations of five objects, and the state is the composition of all permutations so far.
   It is generally believed to need transitions that mix state coordinates, which our diagonal ones, negative or not, don't do. Can any model here learn it at length 16? What would you change in the Mamba?
2. **How much negative?** We mapped `a` to `2a - 1`. Try `1.5a - 0.5` (range -0.5 to 1) or a map with a learned scale. Where does parity stop working?
3. **A fairer Transformer.** Give the Transformer learned positions, more layers or a longer training run, and test it at length 64. How much of its bracket failure was extrapolation, and how much the model?
4. **Probe the negative-eigenvalue Mamba.** Fit the probe of Part 3 to its recurrent state on parity. Is parity a single direction, and does a transplant work there too?
5. **Where does the drift start?** In the hunt above, the errors are off by one. Use `cache_after_position` to find the first position at which a state's probe reading disagrees with the true depth.

## Further reading

- Gu and Dao, [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752) (2023), the model we use.
- Merrill, Petty and Sabharwal, [*The Illusion of State in State-Space Models*](https://arxiv.org/abs/2404.08819) (2024), on why the diagonal, positive transitions of Mamba can't track some states.
- Grazzi et al., [*Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*](https://arxiv.org/abs/2411.12537) (2024), the source of the change used in Part 1.
- Lahoti et al., [*Mamba-3: Improved Sequence Modeling using State Space Principles*](https://arxiv.org/abs/2603.15569) (2026), whose transitions are not confined to positive numbers.
- Li et al., [*Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task*](https://arxiv.org/abs/2210.13382) (2023), the probe-then-intervene recipe used in Parts 3 and 4.
  ARENA's [1.5.3 OthelloGPT](https://learn.arena.education/chapter1_transformer_interp/53_othellogpt/) walks through it.
'''
