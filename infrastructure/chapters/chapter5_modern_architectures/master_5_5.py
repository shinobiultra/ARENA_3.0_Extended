# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Three models, two tasks", "icon": "1-circle-fill", "subtitle": "(45%)"},
    {"title": "Decode the recurrent cache", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Transplant the state", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"}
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
Tell a model whether it has seen an even or an odd number of 1s so far. That's **parity**: one bit of state, flipped by every 1. It's the simplest task where a model has to carry something forward and change it, and it splits architectures cleanly.

We'll train three tiny models on 16-token strings of bits and then test them on strings up to 128 tokens long:

- a one-layer **Mamba** (the 5.3 model, about 8,700 parameters);
- the same Mamba with one line changed, so that its state transition can be **negative** and the state can flip sign (the trick behind Mamba-3-style state tracking);
- a two-layer causal **Transformer** of about the same size.

One of the three tracks parity perfectly out to 128 tokens. You'll predict which before you see it, and then why the other two can't. The same three models also learn **bracket depth** (how many brackets are open), where the picture changes.

Then we open the recurrent model and look for the state. A linear probe reads the bracket depth out of the Mamba's cache. And if you copy one sequence's cache into another, the model's next eight predictions follow the donor sequence exactly (8 of 8), while a random edit of the same size gets none of them.

In this section you will:

- generate two exact state-tracking tasks, bracket depth and parity;
- train a Mamba, a Mamba with negative eigenvalues and a Transformer at length 16, and test them on sequences up to 8 times longer (the signature result: accuracy against test length, with majority-class and shuffled-label controls on the same axes);
- read the depth out of the recurrent cache with a probe, against a shuffled-label probe;
- transplant one sequence's state into another and watch the future follow it, against a random edit of the same size.

**Prerequisites:** [1.1] Transformers from Scratch and [5.3] Mamba from Scratch.

**Setup.** Everything runs on a laptop CPU, with no downloads. The whole notebook runs in about 1 minute.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Three models, two tasks

We generate bracket depth and parity with exact labels at every token, train a Mamba on bracket depth, then add a state transition that can go negative and a small Transformer. All three are trained at length 16 and tested at lengths up to 128.

> ##### Learning Objectives
>
> - Generate state-tracking tasks whose correct state is known at every token.
> - Implement the negative-eigenvalue transition and a matched causal Transformer.
> - Measure length generalization against majority-class and shuffled-label controls.
> - Understand why a state that can only shrink can't count parity.

### 2️⃣ Decode the recurrent cache

We step the Mamba one token at a time, save its recurrent state after every token, and fit a linear probe that reads bracket depth from it.

> ##### Learning Objectives
>
> - Collect a recurrent model's cached state at every position.
> - Fit a standardized ridge probe and compare it with a shuffled-label probe.
> - Measure where the probe weakens on longer sequences.

### 3️⃣ Transplant the state

We copy the state of one sequence into another mid-sequence and check whether the model's future predictions follow the donor.

> ##### Learning Objectives
>
> - Edit only the recurrent state while keeping the convolution history and the future tokens fixed.
> - Compare an exact transplant with a random edit of the same size.
> - Understand what a transplant shows (the cache is sufficient) and what it doesn't (that training put the depth there).

### 🎯 Held-out Quiz

Five predictions about runs you haven't seen, scored locally.

### ☆ Bonus

Hunt the model's most confident mistakes, an open question about permutations, what this lesson doesn't show, and further reading.
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
from torch import nn
import torch.nn.functional as F

chapter = "chapter5_modern_architectures"
section = "part5_state_tracking"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
exercises_dir = root_dir / chapter / "exercises"
assets_dir = exercises_dir / section / "media"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_state_tracking.tests as tests
from part5_state_tracking.mamba_backbone import MambaConfig, TinyMambaModel, discretize_selective_scan

# The models here are tiny, so a few CPU threads are faster than many.
t.set_num_threads(min(4, t.get_num_threads()))
SAVE_FIGURES = True


@dataclass(frozen=True)
class StateTrackingBatch:
    tokens: t.Tensor
    states: t.Tensor
    task: str
    vocab: dict[int, str]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Three models, two tasks
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 1. Start from exact latent ground truth

Token `1` is `(` and token `0` is `)`. The state after position $t$ is

$$d_t = \sum_{i=0}^{t} (2x_i - 1).$$

We sample actions at random but force `(` at depth zero and `)` at `max_depth`.
This keeps every prefix valid without clipping the label after an impossible action.
The task is deliberately small: it gives us the exact answer before we inspect a model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - generate valid actions and exact depth

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `generate_bracket_depth_task`. Store the depth after every action.

<details><summary>Expected output</summary>

```text
All tests in `test_generate_bracket_depth_task_is_bounded_and_consistent` passed!
exact recurrence: True; bounds: [0, 3]
```

The trajectory plot should move by exactly one at every token and never leave `[0, 3]`.
</details>

<details><summary>Help - common bug: clipping depth after an invalid action</summary>

Track one `depth` value per batch element. Sample an open/close proposal, override it at
the boundaries, then update and record the depth. Clipping after the update would make
the token and state disagree.
</details>

<details><summary>Interpretation</summary>

These labels are exact properties of the generated sequence. They are not probe outputs,
model predictions, or a hidden implementation. Every later claim is measured against this
visible trajectory.
</details>

<details><summary>Worked formulation</summary>

```python
        def generate_bracket_depth_task(
    batch: int,
    seq_len: int,
    *,
    max_depth: int = 3,
    seed: int = 0,
) -> StateTrackingBatch:
    """Generate bracket actions labelled by the bounded nonnegative stack depth."""

    generator = t.Generator().manual_seed(seed)
    tokens = t.zeros(batch, seq_len, dtype=t.long)
    states = t.zeros(batch, seq_len, dtype=t.long)
    depth = t.zeros(batch, dtype=t.long)

    for pos in range(seq_len):
        proposed_open = t.randint(0, 2, (batch,), generator=generator).bool()
        must_open = depth == 0
        must_close = depth == max_depth
        open_token = (proposed_open | must_open) & ~must_close
        depth = depth + t.where(open_token, t.ones_like(depth), -t.ones_like(depth))
        tokens[:, pos] = open_token.long()
        states[:, pos] = depth

    return StateTrackingBatch(
        tokens=tokens,
        states=states,
        task="bracket_depth",
        vocab={0: ")", 1: "("},
    )

```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def generate_bracket_depth_task(
#     batch: int,
#     seq_len: int,
#     *,
#     max_depth: int = 3,
#     seed: int = 0,
# ) -> StateTrackingBatch:
#     """Generate valid bracket actions and exact depth after every token."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def generate_bracket_depth_task(
    batch: int,
    seq_len: int,
    *,
    max_depth: int = 3,
    seed: int = 0,
) -> StateTrackingBatch:
    """Generate bracket actions labelled by the bounded nonnegative stack depth."""

    generator = t.Generator().manual_seed(seed)
    tokens = t.zeros(batch, seq_len, dtype=t.long)
    states = t.zeros(batch, seq_len, dtype=t.long)
    depth = t.zeros(batch, dtype=t.long)

    for pos in range(seq_len):
        proposed_open = t.randint(0, 2, (batch,), generator=generator).bool()
        must_open = depth == 0
        must_close = depth == max_depth
        open_token = (proposed_open | must_open) & ~must_close
        depth = depth + t.where(open_token, t.ones_like(depth), -t.ones_like(depth))
        tokens[:, pos] = open_token.long()
        states[:, pos] = depth

    return StateTrackingBatch(
        tokens=tokens,
        states=states,
        task="bracket_depth",
        vocab={0: ")", 1: "("},
    )
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** in a 24-token sequence with `max_depth=3`, how many of the tokens do you expect to be forced (an open at depth 0 or a close at depth 3) rather than sampled?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_generate_bracket_depth_task_is_bounded_and_consistent(
        generate_bracket_depth_task
    )

if MAIN:
    cold_open = generate_bracket_depth_task(batch=1, seq_len=24, max_depth=3, seed=7)
if MAIN:
    deltas = t.where(cold_open.tokens.bool(), 1, -1)
if MAIN:
    exact = t.equal(cold_open.states, deltas.cumsum(dim=-1))
if MAIN:
    actions = "".join(cold_open.vocab[int(token)] for token in cold_open.tokens[0])
if MAIN:
    print("actions:", actions)
if MAIN:
    print("depths: ", " ".join(map(str, cold_open.states[0].tolist())))
if MAIN:
    print(
        f"exact recurrence: {exact}; bounds: "
        f"[{cold_open.states.min().item()}, {cold_open.states.max().item()}]"
    )

if MAIN:
    fig, ax = plt.subplots(figsize=(10, 2.8))
if MAIN:
    positions = t.arange(cold_open.tokens.shape[1])
if MAIN:
    ax.step(positions, cold_open.states[0], where="mid", linewidth=2.2, color="#176b87")
if MAIN:
    open_mask = cold_open.tokens[0].bool()
if MAIN:
    ax.scatter(
        positions[open_mask], cold_open.states[0, open_mask],
        color="#d1495b", edgecolor="white", linewidth=0.7, label="(", zorder=3,
    )
if MAIN:
    ax.scatter(
        positions[~open_mask], cold_open.states[0, ~open_mask],
        color="#3f51b5", edgecolor="white", linewidth=0.7, label=")", zorder=3,
    )
if MAIN:
    ax.set(title="Exact bracket-depth trajectory", xlabel="position", ylabel="depth")
if MAIN:
    ax.set_yticks(range(4))
if MAIN:
    ax.grid(axis="y", alpha=0.2)
if MAIN:
    ax.legend(title="action", frameon=False, ncol=2)
if MAIN:
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 2. Train a tiny Mamba to track depth

We reuse `MambaConfig` and `TinyMambaModel` from 5.3: the embedding, causal convolution, selective scan, recurrent cache and RMS norm are the ones you built there. We add only a linear head that predicts one of the four depths at every token.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - expose token states and write the training loop

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `encode`, `forward`, and `train_state_tracker_cpu`. The model must emit one
depth distribution per token, and the optimizer must train on all token positions.

<details><summary>Expected output</summary>

```text
All tests in `test_mamba_state_tracker_shapes` passed!
All tests in `test_cpu_training_reduces_loss` passed!
ID length 16 accuracy: above 0.95
OOD length 32 accuracy: above 0.90
```
</details>

<details><summary>Help - common bug: training only the final token</summary>

`TinyMambaModel(input_ids)` returns `(hidden_states, cache)`. Apply the head to every
`(batch, position, d_model)` vector. Flatten only the first two axes when computing
cross-entropy.
</details>

<details><summary>Interpretation</summary>

Length 32 is OOD because training uses length 16. The majority-depth baseline checks
whether accuracy comes from predicting the most common bounded-walk state. This result
establishes behavior; it does not yet locate the state in the recurrence.
</details>

<details><summary>Worked formulation</summary>

```python
        class TinyMambaStateClassifier(nn.Module):
    """Tiny supervised Mamba organism for bracket-depth state tracking."""

    def __init__(self, num_states: int = 4):
        super().__init__()
        config = MambaConfig(
            vocab_size=2,
            d_model=32,
            d_inner=64,
            d_state=8,
            d_conv=3,
            dt_rank=4,
            num_layers=1,
            tie_word_embeddings=False,
        )
        self.backbone = TinyMambaModel(config)
        self.head = nn.Linear(config.d_model, num_states)

    def encode(self, input_ids: t.Tensor) -> t.Tensor:
        hidden_states, _ = self.backbone(input_ids)
        return hidden_states

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        return_hidden_states: bool = False,
    ) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
        hidden_states = self.encode(input_ids)
        logits = self.head(hidden_states)
        if return_hidden_states:
            return logits, hidden_states
        return logits

def train_state_tracker_cpu(
    *,
    steps: int = 160,
    batch_size: int = 64,
    seq_len: int = 16,
    max_depth: int = 3,
    seed: int = 0,
) -> tuple[TinyMambaStateClassifier, list[float]]:
    """Train the section 5.3 tiny Mamba path on exact bracket-depth labels."""

    t.manual_seed(seed)
    model = TinyMambaStateClassifier(num_states=max_depth + 1).cpu()
    optimizer = t.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    losses: list[float] = []

    model.train()
    for step in range(steps):
        batch = generate_bracket_depth_task(
            batch=batch_size,
            seq_len=seq_len,
            max_depth=max_depth,
            seed=seed + step,
        )
        logits = model(batch.tokens)
        loss = F.cross_entropy(
            logits.flatten(0, 1),
            batch.states.flatten(),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))

    return model.eval(), losses

```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class TinyMambaStateClassifier(nn.Module):
#     """One-layer Mamba model organism with one depth prediction per token."""

#     def __init__(self, num_states: int = 4):
#         super().__init__()
#         config = MambaConfig(
#             vocab_size=2,
#             d_model=32,
#             d_inner=64,
#             d_state=8,
#             d_conv=3,
#             dt_rank=4,
#             num_layers=1,
#             tie_word_embeddings=False,
#         )
#         self.backbone = TinyMambaModel(config)
#         self.head = nn.Linear(config.d_model, num_states)

#     def encode(self, input_ids: t.Tensor) -> t.Tensor:
#         raise NotImplementedError()

#     def forward(
#         self,
#         input_ids: t.Tensor,
#         *,
#         return_hidden_states: bool = False,
#     ) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
#         raise NotImplementedError()


# def train_state_tracker_cpu(
#     *,
#     steps: int = 160,
#     batch_size: int = 64,
#     seq_len: int = 16,
#     max_depth: int = 3,
#     seed: int = 0,
# ) -> tuple[TinyMambaStateClassifier, list[float]]:
#     """Train on exact labels and return the model plus one loss per step."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
class TinyMambaStateClassifier(nn.Module):
    """Tiny supervised Mamba organism for bracket-depth state tracking."""

    def __init__(self, num_states: int = 4):
        super().__init__()
        config = MambaConfig(
            vocab_size=2,
            d_model=32,
            d_inner=64,
            d_state=8,
            d_conv=3,
            dt_rank=4,
            num_layers=1,
            tie_word_embeddings=False,
        )
        self.backbone = TinyMambaModel(config)
        self.head = nn.Linear(config.d_model, num_states)

    def encode(self, input_ids: t.Tensor) -> t.Tensor:
        hidden_states, _ = self.backbone(input_ids)
        return hidden_states

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        return_hidden_states: bool = False,
    ) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
        hidden_states = self.encode(input_ids)
        logits = self.head(hidden_states)
        if return_hidden_states:
            return logits, hidden_states
        return logits

def train_state_tracker_cpu(
    *,
    steps: int = 160,
    batch_size: int = 64,
    seq_len: int = 16,
    max_depth: int = 3,
    seed: int = 0,
) -> tuple[TinyMambaStateClassifier, list[float]]:
    """Train the section 5.3 tiny Mamba path on exact bracket-depth labels."""

    t.manual_seed(seed)
    model = TinyMambaStateClassifier(num_states=max_depth + 1).cpu()
    optimizer = t.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    losses: list[float] = []

    model.train()
    for step in range(steps):
        batch = generate_bracket_depth_task(
            batch=batch_size,
            seq_len=seq_len,
            max_depth=max_depth,
            seed=seed + step,
        )
        logits = model(batch.tokens)
        loss = F.cross_entropy(
            logits.flatten(0, 1),
            batch.states.flatten(),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))

    return model.eval(), losses
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the model is trained on length 16 only. On length-32 sequences, will its accuracy on the *last eight* tokens stay close to its length-16 accuracy, or fall towards the 0.35 you'd get by always guessing the most common depth?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_mamba_state_tracker_shapes(TinyMambaStateClassifier)
if MAIN:
    tests.test_cpu_training_reduces_loss(train_state_tracker_cpu)

if MAIN:
    model, training_losses = train_state_tracker_cpu(
        steps=160,
        batch_size=64,
        seq_len=16,
        max_depth=3,
        seed=0,
    )


@t.inference_mode()
def evaluate_tracker(model, *, seq_len: int, seed: int, batch_size: int = 128, max_depth: int = 3):
    batch = generate_bracket_depth_task(
        batch=batch_size,
        seq_len=seq_len,
        max_depth=max_depth,
        seed=seed,
    )
    logits = model(batch.tokens)
    predictions = logits.argmax(dim=-1)
    accuracy = predictions.eq(batch.states).float().mean().item()
    late_accuracy = predictions[:, -8:].eq(batch.states[:, -8:]).float().mean().item()
    position_accuracy = predictions.eq(batch.states).float().mean(dim=0)
    return batch, logits, accuracy, late_accuracy, position_accuracy


if MAIN:
    id_batch, id_logits, id_accuracy, id_late_accuracy, id_position_accuracy = evaluate_tracker(
        model, seq_len=16, seed=1000
    )
if MAIN:
    ood_batch, ood_logits, ood_accuracy, ood_late_accuracy, ood_position_accuracy = evaluate_tracker(
        model, seq_len=32, seed=2000
    )
if MAIN:
    majority_baseline = (
        t.bincount(ood_batch.states.flatten(), minlength=4).max().item()
        / ood_batch.states.numel()
    )
if MAIN:
    print(f"loss: {training_losses[0]:.3f} -> {training_losses[-1]:.3f}")
if MAIN:
    print(f"ID length 16 accuracy: {id_accuracy:.3f}")
if MAIN:
    print(f"OOD length 32 accuracy: {ood_accuracy:.3f}")
if MAIN:
    print(f"OOD final-8 accuracy: {ood_late_accuracy:.3f}")
if MAIN:
    print(f"majority-depth baseline: {majority_baseline:.3f}")

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
if MAIN:
    axes[0].plot(training_losses, color="#176b87")
if MAIN:
    axes[0].set(title="Training curve", xlabel="optimizer step", ylabel="cross-entropy")
if MAIN:
    axes[1].plot(range(16), id_position_accuracy, label="ID length 16", color="#176b87")
if MAIN:
    axes[1].plot(range(32), ood_position_accuracy, label="OOD length 32", color="#d1495b")
if MAIN:
    axes[1].axhline(majority_baseline, color="#555555", linestyle="--", label="majority")
if MAIN:
    axes[1].set(title="Accuracy by position", xlabel="position", ylabel="accuracy", ylim=(0, 1.03))
if MAIN:
    axes[1].legend(frameon=False)
if MAIN:
    fig.tight_layout()
if MAIN:
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The model is near-perfect at its training length and still strong at twice that length, far above the majority-depth baseline. Accuracy sags towards the end of the longer sequences: the state the model carries is good but not exact, and small errors build up over positions it never saw in training. This is behaviour only. It doesn't yet say *where* the depth lives inside the model; Parts 2 and 3 look for it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 3. Parity, and a state that can flip

Bracket depth went well. Now a task that looks easier: **parity**. Each token is a bit, and the state after position $i$ is whether the number of 1s so far is even (0) or odd (1). Every 1 flips the state; every 0 leaves it alone.

Think about what a Mamba's recurrence can do with that. Each channel of its state is updated as $h_t = \bar a_t \, h_{t-1} + \bar b_t$, with $\bar a_t = \exp(\Delta_t A)$ and $A < 0$, so $\bar a_t$ is always between 0 and 1. Multiplying by a number in $(0, 1)$ can keep the old state (close to 1) or shrink it towards zero (close to 0), but it can never turn a positive state negative. A toy example: start at $h = 1$ and see a 1. To flip, you'd need $h \to -1$. The best a transition in $(0, 1)$ can do is wipe $h$ to 0 and write a fresh value with $\bar b_t$, but the fresh value depends only on the current token, not on whether the count was odd or even before it. So the old parity is lost.

Now allow the transition to be negative. If we use $2\bar a_t - 1$ instead of $\bar a_t$, the transition ranges over $(-1, 1)$. A token with a large $\Delta$ gives a transition near $-1$, which flips the sign of the state; a token with $\Delta$ near 0 gives a transition near $+1$, which keeps it. That is exactly parity, with the sign of $h$ as the bit. This is the change behind Mamba-3-style state tracking (Grazzi et al., 2024): eigenvalues of the state transition in $(-1, 1)$ instead of $(0, 1)$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - generate the parity task

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `generate_parity_task`: uniformly random bits, and as the state after each position the parity of the 1s up to and including that position. Use a `t.Generator` seeded with `seed`, so the same seed gives the same batch.

<details><summary>Help - my states are off by one position</summary>

The state at position $i$ includes token $i$ itself. `tokens.cumsum(dim=-1) % 2` gives exactly that; a version that starts the count at the previous position (an exclusive prefix sum) will fail the test.
</details>

<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def generate_parity_task(batch: int, seq_len: int, *, seed: int = 0) -> StateTrackingBatch:
#     """Random bits labelled by the parity of the 1s seen so far (inclusive)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def generate_parity_task(batch: int, seq_len: int, *, seed: int = 0) -> StateTrackingBatch:
    """Random bits labelled by the parity of the 1s seen so far (inclusive)."""
    generator = t.Generator().manual_seed(seed)
    tokens = t.randint(0, 2, (batch, seq_len), generator=generator)
    states = tokens.cumsum(dim=-1) % 2
    return StateTrackingBatch(tokens=tokens, states=states, task="parity", vocab={0: "0", 1: "1"})
# END SOLUTION


if MAIN:
    tests.test_generate_parity_task(generate_parity_task)
    example = generate_parity_task(batch=1, seq_len=12, seed=0)
    print("bits:  ", " ".join(map(str, example.tokens[0].tolist())))
    print("parity:", " ".join(map(str, example.states[0].tolist())))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - let the state transition go negative

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Every block of the 5.3 backbone gets its recurrence coefficients from `block.discretize(u, delta, A_log, B)`, which by default is `discretize_selective_scan` and returns `(a_bar, b_bar)`. Implement:

- `negative_eigenvalue_discretization`, which returns $(2\bar a - 1, \bar b)$: the same input term, with the transition moved from $(0, 1)$ to $(-1, 1)$;
- `allow_negative_eigenvalues(model)`, which installs it on every block of a `TinyMambaStateClassifier` (`model.backbone.layers`) and returns the model.

The test builds a hand state with a huge $\Delta$, so that $\bar a \approx 0$ and the new transition is $\approx -1$, and checks that the state flips sign at every step.

<details><summary>Help - which term do I change?</summary>

Only the transition. Leave $\bar b$ alone: the model still writes new information the same way, it just gains the ability to flip what it already holds.
</details>

<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def negative_eigenvalue_discretization(u, delta, A_log, B) -> tuple[t.Tensor, t.Tensor]:
#     """Like discretize_selective_scan, but with the transition rescaled from (0, 1) to (-1, 1)."""
#     raise NotImplementedError()
#
#
# def allow_negative_eigenvalues(model: TinyMambaStateClassifier) -> TinyMambaStateClassifier:
#     """Install negative_eigenvalue_discretization on every block, and return the model."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def negative_eigenvalue_discretization(u, delta, A_log, B) -> tuple[t.Tensor, t.Tensor]:
    """Like discretize_selective_scan, but with the transition rescaled from (0, 1) to (-1, 1)."""
    a_bar, b_bar = discretize_selective_scan(u, delta, A_log, B)
    return 2 * a_bar - 1, b_bar


def allow_negative_eigenvalues(model: TinyMambaStateClassifier) -> TinyMambaStateClassifier:
    """Install negative_eigenvalue_discretization on every block, and return the model."""
    for block in model.backbone.layers:
        block.discretize = negative_eigenvalue_discretization
    return model
# END SOLUTION


if MAIN:
    tests.test_negative_eigenvalue_discretization(negative_eigenvalue_discretization)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a matched causal Transformer

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

The third model is a two-layer causal Transformer with `d_model=24`, 4 heads and an MLP of width 48, about 9,800 parameters against the Mamba's 8,700. You built every piece of this in 1.1, so here you can use `nn.TransformerEncoderLayer` (`batch_first=True`, `norm_first=True`, `dropout=0.0`) with a causal mask.

It needs positions. Learned position embeddings would be untrained beyond length 16, which would fail long sequences for a boring reason. Use fixed sinusoidal encodings computed for whatever length comes in: for position $p$ and even index $2i$, $\sin(p / 10000^{2i/d})$, and $\cos$ of the same at index $2i + 1$.

The test checks the output shape, that changing late tokens can't change early logits, and that the model runs on 300-token sequences.

<details><summary>Help - the causality test fails</summary>

Pass `mask=nn.Transformer.generate_square_subsequent_mask(seq_len)` and `is_causal=True` to the encoder. Without the mask every position attends to the future.
</details>

<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class TinyTransformerClassifier(nn.Module):
#     """Two-layer causal Transformer with sinusoidal positions and one state prediction per token."""
#
#     def __init__(self, num_states: int, d_model: int = 24, num_layers: int = 2, num_heads: int = 4, d_mlp: int = 48):
#         super().__init__()
#         raise NotImplementedError()
#
#     def forward(self, input_ids: t.Tensor) -> t.Tensor:
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class TinyTransformerClassifier(nn.Module):
    """Two-layer causal Transformer with sinusoidal positions and one state prediction per token."""

    def __init__(self, num_states: int, d_model: int = 24, num_layers: int = 2, num_heads: int = 4, d_mlp: int = 48):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(2, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, d_mlp, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, num_states)

    def positions(self, seq_len: int) -> t.Tensor:
        position = t.arange(seq_len, dtype=t.float32)[:, None]
        index = t.arange(0, self.d_model, 2, dtype=t.float32)
        angle = position / 10000 ** (index / self.d_model)
        encoding = t.zeros(seq_len, self.d_model)
        encoding[:, 0::2] = t.sin(angle)
        encoding[:, 1::2] = t.cos(angle)
        return encoding

    def forward(self, input_ids: t.Tensor) -> t.Tensor:
        seq_len = input_ids.shape[1]
        hidden = self.embed(input_ids) + self.positions(seq_len).to(input_ids.device)
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=input_ids.device)
        return self.head(self.encoder(hidden, mask=mask, is_causal=True))
# END SOLUTION


if MAIN:
    tests.test_tiny_transformer_classifier(TinyTransformerClassifier)
    for name, candidate in [
        ("Mamba", TinyMambaStateClassifier(num_states=2)),
        ("Transformer", TinyTransformerClassifier(num_states=2)),
    ]:
        print(f"{name:<12} {sum(p.numel() for p in candidate.parameters()):,} parameters")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 4. Three models, two tasks, longer sequences

The sweep below trains each of the three models on each task at length 16 (300 steps, batch 64, three seeds each) and then measures token accuracy on fresh sequences of length 16, 32, 64 and 128. The training loop is the one you wrote in Section 2, generalized to any model and task. Two controls go on the same axes:

- **majority class**: always predict the most common state at that length (0.5 for parity, about 0.35 for depth);
- **shuffled labels**: the negative-eigenvalue Mamba trained on the same sequences with the labels shuffled across positions, so the tokens no longer determine the target.

It takes about half a minute on a laptop CPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

TASKS = {
    "bracket depth": (lambda batch, seq_len, seed: generate_bracket_depth_task(batch, seq_len, max_depth=3, seed=seed), 4),
    "parity": (lambda batch, seq_len, seed: generate_parity_task(batch, seq_len, seed=seed), 2),
}
MODEL_KINDS = ["Mamba", "Mamba, negative eigenvalues", "Transformer"]
TEST_LENGTHS = (16, 32, 64, 128)
SWEEP_SEEDS = (0, 1, 2)


def build_model(kind: str, num_states: int, seed: int) -> nn.Module:
    t.manual_seed(seed)
    if kind == "Transformer":
        return TinyTransformerClassifier(num_states)
    model = TinyMambaStateClassifier(num_states)
    return allow_negative_eigenvalues(model) if kind == "Mamba, negative eigenvalues" else model


def train_on_task(model, make_batch, *, steps=300, batch_size=64, seq_len=16, seed=0, shuffle_labels=False):
    """Section 2's training loop for any model and task; returns the model in eval mode."""
    optimizer = t.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    shuffler = t.Generator().manual_seed(seed + 12345)
    model.train()
    for step in range(steps):
        batch = make_batch(batch_size, seq_len, seed * 100_000 + step)
        labels = batch.states
        if shuffle_labels:
            labels = labels.flatten()[t.randperm(labels.numel(), generator=shuffler)].view_as(labels)
        loss = F.cross_entropy(model(batch.tokens).flatten(0, 1), labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@t.inference_mode()
def accuracy_at_length(model, make_batch, seq_len: int, *, seed: int = 999, batch_size: int = 256) -> float:
    batch = make_batch(batch_size, seq_len, seed)
    return model(batch.tokens).argmax(dim=-1).eq(batch.states).float().mean().item()


@t.inference_mode()
def majority_at_length(make_batch, seq_len: int, *, seed: int = 999, batch_size: int = 256) -> float:
    states = make_batch(batch_size, seq_len, seed).states
    return t.bincount(states.flatten()).max().item() / states.numel()


def length_sweep(task: str, lengths=TEST_LENGTHS, seeds=SWEEP_SEEDS):
    """Train every model kind on `task` at length 16 for each seed; return accuracies, models and controls."""
    make_batch, num_states = TASKS[task]
    accuracy = {kind: t.zeros(len(seeds), len(lengths)) for kind in MODEL_KINDS}
    models = {kind: [] for kind in MODEL_KINDS}
    for kind in MODEL_KINDS:
        for row, seed in enumerate(seeds):
            model = train_on_task(build_model(kind, num_states, seed), make_batch, seed=seed)
            models[kind].append(model)
            accuracy[kind][row] = t.tensor([accuracy_at_length(model, make_batch, n) for n in lengths])
    shuffled = train_on_task(
        build_model("Mamba, negative eigenvalues", num_states, 0), make_batch, seed=0, shuffle_labels=True
    )
    controls = {
        "majority class": [majority_at_length(make_batch, n) for n in lengths],
        "shuffled labels": [accuracy_at_length(shuffled, make_batch, n) for n in lengths],
    }
    return accuracy, models, controls

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** which of the three models will still track **parity** at length 64, four times its training length? And will the same model also be the best at bracket depth?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    sweep = {task: length_sweep(task) for task in TASKS}
    for task, (accuracy, _, controls) in sweep.items():
        print(f"\n{task}: token accuracy, mean (min to max) over seeds {SWEEP_SEEDS}")
        print(f"{'':<30}" + "".join(f"{n:>20}" for n in TEST_LENGTHS))
        for kind in MODEL_KINDS:
            cells = [
                f"{acc.mean():.3f} ({acc.min():.3f}-{acc.max():.3f})" for acc in accuracy[kind].T
            ]
            print(f"{kind:<30}" + "".join(f"{c:>20}" for c in cells))
        for name, values in controls.items():
            print(f"{name:<30}" + "".join(f"{v:>20.3f}" for v in values))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    colors = {"Mamba": "#176b87", "Mamba, negative eigenvalues": "#d1495b", "Transformer": "#e9a03b"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (task, (accuracy, _, controls)) in zip(axes, sweep.items()):
        for kind in MODEL_KINDS:
            mean = accuracy[kind].mean(dim=0)
            ax.plot(TEST_LENGTHS, mean, marker="o", color=colors[kind], label=kind)
            ax.fill_between(
                TEST_LENGTHS, accuracy[kind].min(dim=0).values, accuracy[kind].max(dim=0).values,
                color=colors[kind], alpha=0.18,
            )
        ax.plot(TEST_LENGTHS, controls["majority class"], color="#555555", linestyle="--", label="majority class")
        ax.plot(TEST_LENGTHS, controls["shuffled labels"], color="#555555", linestyle=":", marker="x", label="shuffled labels")
        ax.axvline(16, color="#999999", linewidth=0.8)
        ax.set(xscale="log", xticks=TEST_LENGTHS, xticklabels=[str(n) for n in TEST_LENGTHS],
               title=f"{task}", xlabel="test length (trained at 16)", ylim=(0.2, 1.03))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("token accuracy (mean over 3 seeds, band = range)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Which models track state beyond their training length?")
    fig.tight_layout()
    if SAVE_FIGURES:
        fig.savefig(assets_dir / "mamba_state_tracking_signature.png", dpi=150, bbox_inches="tight")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**Parity.** The plain Mamba doesn't solve parity even at length 16, the length it was trained on, and every longer length slides towards the 0.5 of the majority class: its transition can't flip the sign of its state, as Section 3 argued. The Transformer does a little better at 16 and then falls the same way. It can, in principle, attend to every 1 and count, but a two-layer model trained on short strings doesn't find a solution that holds at lengths it never saw. The negative-eigenvalue Mamba is perfect at 16 and stays near-perfect out to 128 on most seeds, with nothing changed but the range of its transition.

**Bracket depth.** Here both Mambas generalize well, because depth is a *counter*, not a flip: open adds one, close subtracts one, and a transition near 1 with a signed write does that. The Transformer is perfect at 16 and falls apart beyond it. The negative-eigenvalue variant doesn't buy much on this task: it's needed for flipping, not for counting.

**Controls.** The shuffled-label model sits at the majority-class line on both tasks, so nothing in the inputs alone gives these accuracies away. Every gap between a model and those two lines is something the model learned about the state.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

The cell below evaluates your Section 2 bracket-depth Mamba (the 160-step model) at one length and seed, and finds the first position where the batch accuracy drops below 0.8. Change `PLAY_SEQ_LEN` and `PLAY_SEED`. How long can sequences get before it fails, and does it fail at the same position for every seed? You can also swap `model` for one of the sweep's models, such as `sweep["parity"][1]["Mamba, negative eigenvalues"][0]`, with `generate_parity_task` in `evaluate_tracker`'s place.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# Change these values and rerun this cell.
if MAIN:
    PLAY_SEQ_LEN = 24
    PLAY_SEED = 3100
    play_batch, play_logits, play_accuracy, play_late, play_position_accuracy = evaluate_tracker(
        model, seq_len=PLAY_SEQ_LEN, seed=PLAY_SEED
    )
    below = (play_position_accuracy < 0.8).nonzero(as_tuple=False).flatten()
    first_below = None if below.numel() == 0 else int(below[0])
    print(f"length {PLAY_SEQ_LEN} accuracy: {play_accuracy:.3f}")
    print(f"final-8 accuracy: {play_late:.3f}")
    print(f"first position below 0.8: {first_below}")
    plt.figure(figsize=(9, 2.8))
    plt.plot(play_position_accuracy, color="#176b87")
    plt.axhline(0.8, color="#d1495b", linestyle="--")
    plt.ylim(0, 1.03)
    plt.xlabel("position")
    plt.ylabel("accuracy")
    plt.title("Where does length generalization weaken?")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Bracket depth and parity both have an exact state at every token, so every accuracy here is measured against the truth.
- A Mamba's transition lives in $(0, 1)$, so it can keep or shrink its state but never flip it. It learns depth (a counter) and generalizes, but it can't learn parity, even at its training length.
- Rescaling the transition to $(-1, 1)$, one line, gives a Mamba that tracks parity far beyond its training length.
- A small causal Transformer fits bracket depth at its training length and fails beyond it; on parity it fails everywhere.
- Majority-class and shuffled-label controls sit on the same axes, and every model result above them is learned.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Decode the recurrent cache
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 3. Decode exact depth from the recurrent SSM cache

A Mamba block carries two cached objects during one-token inference: a short
convolutional history and the recurrent SSM state. We now unroll cached inference and
save the first layer's SSM state after every token. The probe sees only this recurrent
state, never the tokens.

A linear probe asks a simple question: is there a fixed weighted sum of the state's coordinates that rises and falls with the depth? We'll fit it in closed form with ridge regression, one-hot depth as the targets: least squares with a small penalty on the weights, which keeps the solve stable when coordinates are correlated (as the 512 coordinates of this state are). Its main trap is that a big enough probe can fit anything on its training data, so we always score it on held-out sequences, and against a probe fitted to *shuffled* labels: the same state vectors and class counts with the link between them broken. Go deeper: [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

We fit on independent length-16 sequences, evaluate on held-out length-16 sequences, then on length-32 sequences and on their last 16 positions, which the probe's training data never reached.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - collect recurrent states and fit a ridge probe

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

<details><summary>Expected output</summary>

```text
All tests in `test_collect_recurrent_states_matches_full_forward` passed!
All tests in `test_state_probe_recovers_exact_control` passed!
held-out ID probe accuracy: above 0.90
OOD probe accuracy: above 0.75
shuffled-label OOD accuracy: near the majority baseline
```
</details>

<details><summary>Help - common bug: fitting and evaluating the probe on the same positions</summary>

Call the backbone one token at a time with `use_cache=True`. Flatten
`cache[0].ssm_state` across `(d_inner, d_state)`. Standardize each feature before the
ridge solve; otherwise a few large coordinates can dominate the normal equations.
</details>

<details><summary>Interpretation</summary>

Probe accuracy above the shuffled-label control shows linear accessibility. A drop on
late OOD positions is evidence against claiming a perfectly stable state code. The
intervention in the next section asks the stronger causal question.
</details>

<details><summary>Worked formulation</summary>

```python
        @dataclass(frozen=True)
class StateProbe:
    """Standardized linear probe over flattened recurrent SSM states."""

    mean: t.Tensor
    scale: t.Tensor
    weight: t.Tensor
    bias: t.Tensor

@t.inference_mode()
def collect_recurrent_states(
    model: TinyMambaStateClassifier,
    tokens: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Run cached one-token steps and collect logits plus the first-layer SSM state."""

    cache = None
    logits_by_position: list[t.Tensor] = []
    states_by_position: list[t.Tensor] = []
    for position in range(tokens.shape[1]):
        hidden, cache = model.backbone(
            tokens[:, position : position + 1],
            states=cache,
            use_cache=True,
        )
        assert cache is not None and len(cache) == 1
        logits_by_position.append(model.head(hidden))
        states_by_position.append(cache[0].ssm_state.flatten(start_dim=1))

    return t.cat(logits_by_position, dim=1), t.stack(states_by_position, dim=1)

def fit_state_probe(
    recurrent_states: t.Tensor,
    labels: t.Tensor,
    *,
    num_classes: int | None = None,
    ridge: float = 1e-2,
    shuffle_labels: bool = False,
    seed: int = 0,
) -> StateProbe:
    """Fit a standardized closed-form ridge probe to recurrent SSM states."""

    if recurrent_states.shape[:-1] != labels.shape:
        raise ValueError("recurrent state leading dimensions must match labels")
    x = recurrent_states.flatten(0, -2).float()
    y = labels.flatten().long()
    if num_classes is None:
        num_classes = int(labels.max().item()) + 1
    if shuffle_labels:
        generator = t.Generator(device=y.device).manual_seed(seed)
        y = y[t.randperm(y.numel(), generator=generator, device=y.device)]

    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-4)
    standardized = (x - mean) / scale
    design = t.cat([standardized, t.ones(x.shape[0], 1, device=x.device)], dim=-1)
    targets = F.one_hot(y, num_classes=num_classes).float()
    penalty = t.eye(design.shape[-1], device=x.device, dtype=x.dtype)
    penalty[-1, -1] = 0.0
    solution = t.linalg.solve(
        design.T @ design + ridge * penalty,
        design.T @ targets,
    )
    return StateProbe(
        mean=mean,
        scale=scale,
        weight=solution[:-1],
        bias=solution[-1],
    )

def state_probe_logits(recurrent_states: t.Tensor, probe: StateProbe) -> t.Tensor:
    standardized = (recurrent_states.float() - probe.mean) / probe.scale
    return standardized @ probe.weight + probe.bias

def state_probe_accuracy(
    recurrent_states: t.Tensor,
    labels: t.Tensor,
    probe: StateProbe,
    mask: t.Tensor | None = None,
) -> float:
    predictions = state_probe_logits(recurrent_states, probe).argmax(dim=-1)
    if mask is not None:
        predictions = predictions[mask]
        labels = labels[mask]
    return float(predictions.eq(labels).float().mean().item())

```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @dataclass(frozen=True)
# class StateProbe:
#     mean: t.Tensor
#     scale: t.Tensor
#     weight: t.Tensor
#     bias: t.Tensor


# @t.inference_mode()
# def collect_recurrent_states(
#     model: TinyMambaStateClassifier,
#     tokens: t.Tensor,
# ) -> tuple[t.Tensor, t.Tensor]:
#     """Return cached-step logits and flattened first-layer SSM states."""
#     raise NotImplementedError()


# def fit_state_probe(
#     recurrent_states: t.Tensor,
#     labels: t.Tensor,
#     *,
#     num_classes: int | None = None,
#     ridge: float = 1e-2,
#     shuffle_labels: bool = False,
#     seed: int = 0,
# ) -> StateProbe:
#     """Fit a standardized closed-form ridge probe."""
#     raise NotImplementedError()


# def state_probe_logits(recurrent_states: t.Tensor, probe: StateProbe) -> t.Tensor:
#     raise NotImplementedError()


# def state_probe_accuracy(
#     recurrent_states: t.Tensor,
#     labels: t.Tensor,
#     probe: StateProbe,
#     mask: t.Tensor | None = None,
# ) -> float:
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@dataclass(frozen=True)
class StateProbe:
    """Standardized linear probe over flattened recurrent SSM states."""

    mean: t.Tensor
    scale: t.Tensor
    weight: t.Tensor
    bias: t.Tensor

@t.inference_mode()
def collect_recurrent_states(
    model: TinyMambaStateClassifier,
    tokens: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Run cached one-token steps and collect logits plus the first-layer SSM state."""

    cache = None
    logits_by_position: list[t.Tensor] = []
    states_by_position: list[t.Tensor] = []
    for position in range(tokens.shape[1]):
        hidden, cache = model.backbone(
            tokens[:, position : position + 1],
            states=cache,
            use_cache=True,
        )
        assert cache is not None and len(cache) == 1
        logits_by_position.append(model.head(hidden))
        states_by_position.append(cache[0].ssm_state.flatten(start_dim=1))

    return t.cat(logits_by_position, dim=1), t.stack(states_by_position, dim=1)

def fit_state_probe(
    recurrent_states: t.Tensor,
    labels: t.Tensor,
    *,
    num_classes: int | None = None,
    ridge: float = 1e-2,
    shuffle_labels: bool = False,
    seed: int = 0,
) -> StateProbe:
    """Fit a standardized closed-form ridge probe to recurrent SSM states."""

    if recurrent_states.shape[:-1] != labels.shape:
        raise ValueError("recurrent state leading dimensions must match labels")
    x = recurrent_states.flatten(0, -2).float()
    y = labels.flatten().long()
    if num_classes is None:
        num_classes = int(labels.max().item()) + 1
    if shuffle_labels:
        generator = t.Generator(device=y.device).manual_seed(seed)
        y = y[t.randperm(y.numel(), generator=generator, device=y.device)]

    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-4)
    standardized = (x - mean) / scale
    design = t.cat([standardized, t.ones(x.shape[0], 1, device=x.device)], dim=-1)
    targets = F.one_hot(y, num_classes=num_classes).float()
    penalty = t.eye(design.shape[-1], device=x.device, dtype=x.dtype)
    penalty[-1, -1] = 0.0
    solution = t.linalg.solve(
        design.T @ design + ridge * penalty,
        design.T @ targets,
    )
    return StateProbe(
        mean=mean,
        scale=scale,
        weight=solution[:-1],
        bias=solution[-1],
    )

def state_probe_logits(recurrent_states: t.Tensor, probe: StateProbe) -> t.Tensor:
    standardized = (recurrent_states.float() - probe.mean) / probe.scale
    return standardized @ probe.weight + probe.bias

def state_probe_accuracy(
    recurrent_states: t.Tensor,
    labels: t.Tensor,
    probe: StateProbe,
    mask: t.Tensor | None = None,
) -> float:
    predictions = state_probe_logits(recurrent_states, probe).argmax(dim=-1)
    if mask is not None:
        predictions = predictions[mask]
        labels = labels[mask]
    return float(predictions.eq(labels).float().mean().item())
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the model itself gets about 0.9 of the late positions of length-32 sequences right. Will a probe fitted only on length-16 states read the depth there as well as the model does?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_collect_recurrent_states_matches_full_forward(collect_recurrent_states)
if MAIN:
    tests.test_state_probe_recovers_exact_control(fit_state_probe, state_probe_accuracy)

if MAIN:
    probe_train_batch = generate_bracket_depth_task(96, 16, max_depth=3, seed=4000)
if MAIN:
    probe_id_batch = generate_bracket_depth_task(96, 16, max_depth=3, seed=4001)
if MAIN:
    probe_ood_batch = generate_bracket_depth_task(96, 32, max_depth=3, seed=4002)

if MAIN:
    _, probe_train_states = collect_recurrent_states(model, probe_train_batch.tokens)
if MAIN:
    _, probe_id_states = collect_recurrent_states(model, probe_id_batch.tokens)
if MAIN:
    _, probe_ood_states = collect_recurrent_states(model, probe_ood_batch.tokens)

if MAIN:
    state_probe = fit_state_probe(probe_train_states, probe_train_batch.states)
if MAIN:
    shuffled_probe = fit_state_probe(
        probe_train_states,
        probe_train_batch.states,
        shuffle_labels=True,
        seed=77,
    )
if MAIN:
    late_mask = t.zeros_like(probe_ood_batch.states, dtype=t.bool)
if MAIN:
    late_mask[:, 16:] = True
if MAIN:
    probe_metrics = {
        "train": state_probe_accuracy(probe_train_states, probe_train_batch.states, state_probe),
        "heldout_id": state_probe_accuracy(probe_id_states, probe_id_batch.states, state_probe),
        "ood_all": state_probe_accuracy(probe_ood_states, probe_ood_batch.states, state_probe),
        "ood_late": state_probe_accuracy(
            probe_ood_states, probe_ood_batch.states, state_probe, late_mask
        ),
        "shuffled_ood": state_probe_accuracy(
            probe_ood_states, probe_ood_batch.states, shuffled_probe
        ),
    }
if MAIN:
    for name, value in probe_metrics.items():
        print(f"{name:>13}: {value:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The probe reads the depth from held-out length-16 states almost as well as the model predicts it, and the shuffled-label probe sits near the majority baseline, so the depth really is linearly readable from the recurrent state. On the late positions of length-32 sequences the probe drops well below the model's own accuracy. Either the state drifts into a region the probe never saw, or the model reads it with something the linear probe doesn't capture. The model still gets those positions right, so the information is there; the *code* for it has moved.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- Stepping the model one token at a time exposes its recurrent state after every token.
- A ridge probe reads bracket depth from that state far above a shuffled-label probe, so the depth is linearly accessible.
- The probe weakens on positions beyond its training length while the model doesn't: accessible isn't the same as stable.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Transplant the state
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 5. Transplant the recurrent state

We need a counterfactual whose correct continuation is known. The source and donor below
have different depths at position 5 (`0` versus `2`), but they share the last two actions
and every future action. Sharing two actions makes their convolutional caches identical
because `d_conv=3`; only the longer-running SSM state differs.

The targeted edit copies the donor SSM state into the source cache at position 5. The
matched control adds a random SSM delta with exactly the same norm. Both runs then consume
the same source suffix.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - transplant a targeted SSM state

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

<details><summary>Expected output</summary>

```text
All tests in `test_state_transplant_matches_donor_dynamics` passed!
targeted transplant donor-trajectory match: 1.000
matched random donor-trajectory match: 0.000
```
</details>

<details><summary>Help - common bug: replacing the convolutional history with the donor's</summary>

Consume each prefix with cached one-token steps. Construct a new cache whose `conv_state`
comes from the source and whose `ssm_state` comes from the donor. For the control,
normalize a random tensor and scale it to `norm(donor_ssm - source_ssm)`.
</details>

<details><summary>Interpretation</summary>

The exact donor match is a structural causal result: once the full recurrent state and
local convolutional history agree, deterministic future logits agree. The trained model's
accurate donor trajectory connects that state equality to the exact depth task. This does
not identify a single human-readable SSM coordinate.
</details>

<details><summary>Worked formulation</summary>

```python
        @t.inference_mode()
def cache_after_position(
    model: TinyMambaStateClassifier,
    tokens: t.Tensor,
    position: int,
):
    """Return the recurrent cache after consuming tokens through `position`."""

    if not 0 <= position < tokens.shape[1]:
        raise ValueError("position is outside the sequence")
    cache = None
    for index in range(position + 1):
        _, cache = model.backbone(
            tokens[:, index : index + 1],
            states=cache,
            use_cache=True,
        )
    assert cache is not None
    return cache

def transplant_ssm_state(source_cache, donor_cache):
    """Copy only the donor SSM state, preserving the source convolutional history."""

    if len(source_cache) != 1 or len(donor_cache) != 1:
        raise ValueError("this lesson expects a one-layer tiny Mamba")
    state_type = type(source_cache[0])
    return (
        state_type(
            conv_state=source_cache[0].conv_state,
            ssm_state=donor_cache[0].ssm_state,
        ),
    )

def matched_random_state_edit(source_cache, donor_cache, *, seed: int = 0):
    """Add a random SSM-state delta with the transplant delta's exact norm."""

    source_state = source_cache[0]
    target_delta = donor_cache[0].ssm_state - source_state.ssm_state
    generator = t.Generator(device=target_delta.device).manual_seed(seed)
    random_delta = t.randn(
        target_delta.shape,
        generator=generator,
        device=target_delta.device,
        dtype=target_delta.dtype,
    )
    random_delta = random_delta / random_delta.norm().clamp_min(1e-8)
    random_delta = random_delta * target_delta.norm()
    state_type = type(source_state)
    return (
        state_type(
            conv_state=source_state.conv_state,
            ssm_state=source_state.ssm_state + random_delta,
        ),
    )

@t.inference_mode()
def continue_from_cache(
    model: TinyMambaStateClassifier,
    suffix_tokens: t.Tensor,
    cache,
) -> t.Tensor:
    """Continue cached Mamba inference and return one logit vector per suffix token."""

    outputs: list[t.Tensor] = []
    for position in range(suffix_tokens.shape[1]):
        hidden, cache = model.backbone(
            suffix_tokens[:, position : position + 1],
            states=cache,
            use_cache=True,
        )
        outputs.append(model.head(hidden))
    return t.cat(outputs, dim=1)

def make_matched_state_pair() -> tuple[t.Tensor, t.Tensor, int]:
    """Return prefixes with different depths but identical local history and suffix."""

    source = t.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    donor = t.tensor([[1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    return source, donor, 5

@t.inference_mode()
def run_state_transplant(
    model: TinyMambaStateClassifier,
    source_tokens: t.Tensor,
    donor_tokens: t.Tensor,
    edit_position: int,
    *,
    random_seed: int = 0,
) -> dict[str, t.Tensor | float]:
    """Compare an exact donor-state transplant with a matched random SSM edit."""

    conv_width = model.backbone.config.d_conv - 1
    local_start = max(0, edit_position - conv_width + 1)
    if not t.equal(
        source_tokens[:, local_start : edit_position + 1],
        donor_tokens[:, local_start : edit_position + 1],
    ):
        raise ValueError("source and donor must share the convolutional history at the edit")
    if not t.equal(source_tokens[:, edit_position + 1 :], donor_tokens[:, edit_position + 1 :]):
        raise ValueError("source and donor must share the suffix after the edit")

    source_cache = cache_after_position(model, source_tokens, edit_position)
    donor_cache = cache_after_position(model, donor_tokens, edit_position)
    suffix = source_tokens[:, edit_position + 1 :]
    patched_cache = transplant_ssm_state(source_cache, donor_cache)
    random_cache = matched_random_state_edit(
        source_cache,
        donor_cache,
        seed=random_seed,
    )

    source_logits = model(source_tokens)[:, edit_position + 1 :]
    donor_logits = model(donor_tokens)[:, edit_position + 1 :]
    patched_logits = continue_from_cache(model, suffix, patched_cache)
    random_logits = continue_from_cache(model, suffix, random_cache)
    donor_states = t.where(donor_tokens.bool(), 1, -1).cumsum(dim=-1)[:, edit_position + 1 :]

    def score(logits: t.Tensor) -> tuple[float, float]:
        probabilities = logits.softmax(dim=-1)
        predictions = probabilities.argmax(dim=-1)
        accuracy = predictions.eq(donor_states).float().mean().item()
        target_probability = probabilities.gather(-1, donor_states[..., None]).mean().item()
        return float(accuracy), float(target_probability)

    source_match, source_probability = score(source_logits)
    patched_match, patched_probability = score(patched_logits)
    random_match, random_probability = score(random_logits)
    return {
        "source_logits": source_logits,
        "donor_logits": donor_logits,
        "patched_logits": patched_logits,
        "random_logits": random_logits,
        "donor_states": donor_states,
        "source_match": source_match,
        "source_target_probability": source_probability,
        "patched_match": patched_match,
        "patched_target_probability": patched_probability,
        "random_match": random_match,
        "random_target_probability": random_probability,
    }

```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def cache_after_position(
#     model: TinyMambaStateClassifier,
#     tokens: t.Tensor,
#     position: int,
# ):
#     raise NotImplementedError()


# def transplant_ssm_state(source_cache, donor_cache):
#     """Copy the donor SSM state while retaining source convolutional history."""
#     raise NotImplementedError()


# def matched_random_state_edit(source_cache, donor_cache, *, seed: int = 0):
#     """Apply a random edit with the transplant delta's exact norm."""
#     raise NotImplementedError()


# @t.inference_mode()
# def continue_from_cache(
#     model: TinyMambaStateClassifier,
#     suffix_tokens: t.Tensor,
#     cache,
# ) -> t.Tensor:
#     raise NotImplementedError()


# def make_matched_state_pair() -> tuple[t.Tensor, t.Tensor, int]:
#     source = t.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
#     donor = t.tensor([[1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
#     return source, donor, 5


# @t.inference_mode()
# def run_state_transplant(
#     model: TinyMambaStateClassifier,
#     source_tokens: t.Tensor,
#     donor_tokens: t.Tensor,
#     edit_position: int,
#     *,
#     random_seed: int = 0,
# ) -> dict[str, t.Tensor | float]:
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def cache_after_position(
    model: TinyMambaStateClassifier,
    tokens: t.Tensor,
    position: int,
):
    """Return the recurrent cache after consuming tokens through `position`."""

    if not 0 <= position < tokens.shape[1]:
        raise ValueError("position is outside the sequence")
    cache = None
    for index in range(position + 1):
        _, cache = model.backbone(
            tokens[:, index : index + 1],
            states=cache,
            use_cache=True,
        )
    assert cache is not None
    return cache

def transplant_ssm_state(source_cache, donor_cache):
    """Copy only the donor SSM state, preserving the source convolutional history."""

    if len(source_cache) != 1 or len(donor_cache) != 1:
        raise ValueError("this lesson expects a one-layer tiny Mamba")
    state_type = type(source_cache[0])
    return (
        state_type(
            conv_state=source_cache[0].conv_state,
            ssm_state=donor_cache[0].ssm_state,
        ),
    )

def matched_random_state_edit(source_cache, donor_cache, *, seed: int = 0):
    """Add a random SSM-state delta with the transplant delta's exact norm."""

    source_state = source_cache[0]
    target_delta = donor_cache[0].ssm_state - source_state.ssm_state
    generator = t.Generator(device=target_delta.device).manual_seed(seed)
    random_delta = t.randn(
        target_delta.shape,
        generator=generator,
        device=target_delta.device,
        dtype=target_delta.dtype,
    )
    random_delta = random_delta / random_delta.norm().clamp_min(1e-8)
    random_delta = random_delta * target_delta.norm()
    state_type = type(source_state)
    return (
        state_type(
            conv_state=source_state.conv_state,
            ssm_state=source_state.ssm_state + random_delta,
        ),
    )

@t.inference_mode()
def continue_from_cache(
    model: TinyMambaStateClassifier,
    suffix_tokens: t.Tensor,
    cache,
) -> t.Tensor:
    """Continue cached Mamba inference and return one logit vector per suffix token."""

    outputs: list[t.Tensor] = []
    for position in range(suffix_tokens.shape[1]):
        hidden, cache = model.backbone(
            suffix_tokens[:, position : position + 1],
            states=cache,
            use_cache=True,
        )
        outputs.append(model.head(hidden))
    return t.cat(outputs, dim=1)

def make_matched_state_pair() -> tuple[t.Tensor, t.Tensor, int]:
    """Return prefixes with different depths but identical local history and suffix."""

    source = t.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    donor = t.tensor([[1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    return source, donor, 5

@t.inference_mode()
def run_state_transplant(
    model: TinyMambaStateClassifier,
    source_tokens: t.Tensor,
    donor_tokens: t.Tensor,
    edit_position: int,
    *,
    random_seed: int = 0,
) -> dict[str, t.Tensor | float]:
    """Compare an exact donor-state transplant with a matched random SSM edit."""

    conv_width = model.backbone.config.d_conv - 1
    local_start = max(0, edit_position - conv_width + 1)
    if not t.equal(
        source_tokens[:, local_start : edit_position + 1],
        donor_tokens[:, local_start : edit_position + 1],
    ):
        raise ValueError("source and donor must share the convolutional history at the edit")
    if not t.equal(source_tokens[:, edit_position + 1 :], donor_tokens[:, edit_position + 1 :]):
        raise ValueError("source and donor must share the suffix after the edit")

    source_cache = cache_after_position(model, source_tokens, edit_position)
    donor_cache = cache_after_position(model, donor_tokens, edit_position)
    suffix = source_tokens[:, edit_position + 1 :]
    patched_cache = transplant_ssm_state(source_cache, donor_cache)
    random_cache = matched_random_state_edit(
        source_cache,
        donor_cache,
        seed=random_seed,
    )

    source_logits = model(source_tokens)[:, edit_position + 1 :]
    donor_logits = model(donor_tokens)[:, edit_position + 1 :]
    patched_logits = continue_from_cache(model, suffix, patched_cache)
    random_logits = continue_from_cache(model, suffix, random_cache)
    donor_states = t.where(donor_tokens.bool(), 1, -1).cumsum(dim=-1)[:, edit_position + 1 :]

    def score(logits: t.Tensor) -> tuple[float, float]:
        probabilities = logits.softmax(dim=-1)
        predictions = probabilities.argmax(dim=-1)
        accuracy = predictions.eq(donor_states).float().mean().item()
        target_probability = probabilities.gather(-1, donor_states[..., None]).mean().item()
        return float(accuracy), float(target_probability)

    source_match, source_probability = score(source_logits)
    patched_match, patched_probability = score(patched_logits)
    random_match, random_probability = score(random_logits)
    return {
        "source_logits": source_logits,
        "donor_logits": donor_logits,
        "patched_logits": patched_logits,
        "random_logits": random_logits,
        "donor_states": donor_states,
        "source_match": source_match,
        "source_target_probability": source_probability,
        "patched_match": patched_match,
        "patched_target_probability": patched_probability,
        "random_match": random_match,
        "random_target_probability": random_probability,
    }
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** after the transplant, on how many of the eight future tokens will the source sequence's predicted depth match the donor's? And after the random edit of the same size?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_state_transplant_matches_donor_dynamics(
        run_state_transplant,
        make_matched_state_pair,
    )

if MAIN:
    source_tokens, donor_tokens, edit_position = make_matched_state_pair()
if MAIN:
    transplant = run_state_transplant(
        model,
        source_tokens,
        donor_tokens,
        edit_position,
        random_seed=0,
    )
if MAIN:
    print(f"source donor-trajectory match: {transplant['source_match']:.3f}")
if MAIN:
    print(f"targeted transplant donor-trajectory match: {transplant['patched_match']:.3f}")
if MAIN:
    print(f"matched random donor-trajectory match: {transplant['random_match']:.3f}")
if MAIN:
    print(f"targeted mean donor-state probability: {transplant['patched_target_probability']:.3f}")
if MAIN:
    print(f"random mean donor-state probability: {transplant['random_target_probability']:.6f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The transplant makes the source sequence's future predictions match the donor's exactly, and the random edit of the same size matches none of them. Read it carefully, though. The 1.000 is guaranteed by construction: once the SSM state and the convolution history are the same as the donor's, the model is in exactly the donor's position, so its future logits must be the donor's. The test above checks this on an *untrained* model, where it holds just as well. So the transplant shows that the recurrent cache is *sufficient*: everything the model will do next is in it. It doesn't show that training put the depth there. That's what the probe in Part 2 shows, and the two together make the case. The random edit shows that the cache isn't robust to arbitrary changes of that size. Only a change in the right direction moves the model to the donor's state.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 2]})
    names = ["source\n(no edit)", "exact\ntransplant", "random edit\n(same norm)"]
    values = [transplant["source_match"], transplant["patched_match"], transplant["random_match"]]
    bars = axes[0].bar(names, values, color=["#777777", "#176b87", "#d1495b"])
    axes[0].bar_label(bars, fmt="%.3f", padding=3)
    axes[0].set(title="Future matches the donor's depth", ylabel="fraction of the 8 future tokens", ylim=(0, 1.15))
    trajectory_matrix = t.stack([
        transplant["donor_states"][0],
        transplant["source_logits"].argmax(dim=-1)[0],
        transplant["patched_logits"].argmax(dim=-1)[0],
        transplant["random_logits"].argmax(dim=-1)[0],
    ])
    image = axes[1].imshow(trajectory_matrix, aspect="auto", cmap="viridis", vmin=0, vmax=3)
    axes[1].set(title="Predicted depth after the edit", xlabel="steps after the edit",
                yticks=range(4), yticklabels=["donor (truth)", "source", "exact transplant", "random edit"])
    for row in range(trajectory_matrix.shape[0]):
        for col in range(trajectory_matrix.shape[1]):
            axes[1].text(col, row, int(trajectory_matrix[row, col]), ha="center", va="center", color="white")
    fig.colorbar(image, ax=axes[1], ticks=range(4), shrink=0.8)
    fig.tight_layout()
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- The recurrent state is the only thing a Mamba carries between tokens apart from a short convolution history, so copying it (with that history held fixed) copies the model's whole future.
- An exact transplant reproduces the donor's future; a random edit of the same size doesn't. The cache is sufficient, and only edits in the right direction move the model to the donor.
- Sufficiency is structural: it holds on an untrained model too. Learning is what the probe in Part 2 shows.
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
You've generated two state-tracking tasks, trained three kinds of model on them, probed a Mamba's recurrent state and transplanted it. We ran five more experiments with the same code and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a method, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half. The ranking earns one point per correctly ordered pair, and the one-word answer is right or wrong. There are 17 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Three times the training length &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Section 2 you evaluated your 160-step bracket-depth Mamba at length 16 and at length 32.

**This question changes.** The length, to 48, averaged over three fresh batches (seeds 1, 2 and 3).

```diff
- evaluate_tracker(model, seq_len=32, seed=2000)
+ evaluate_tracker(model, seq_len=48, seed=s)   # s = 1, 2, 3
```

**What is the token accuracy over the whole sequence?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.80 | 0.80 to 0.88 | 0.88 to 0.94 | above 0.94 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Parity at 256 tokens &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Section 4 you measured parity accuracy out to length 128 for the three models trained at 16.

**This question changes.** The test length, to 256 (16 times the training length), with the same trained models, averaged over their three seeds.

```diff
- accuracy_at_length(model, make_batch, 128)
+ accuracy_at_length(model, make_batch, 256)
```

**Rank `MAMBA`, `NEGATIVE` (the negative-eigenvalue Mamba) and `TRANSFORMER` by mean accuracy, lowest first, writing `=` for models within 0.05 of each other.** For example `TRANSFORMER < MAMBA = NEGATIVE`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Deeper brackets &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Section 2 you trained the Mamba for 160 steps on bracket depth with `max_depth=3` and measured accuracy at length 16.

**This question changes.** The maximum depth, to 4 (five states instead of four), with seeds 0, 1 and 2. Everything else is as in Section 2.

```diff
- train_state_tracker_cpu(steps=160, batch_size=64, seq_len=16, max_depth=3, seed=0)
+ train_state_tracker_cpu(steps=160, batch_size=64, seq_len=16, max_depth=4, seed=s)   # s = 0, 1, 2
```

**What is the mean accuracy at length 16 (on fresh sequences with `max_depth=4`)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.70 | 0.70 to 0.85 | 0.85 to 0.92 | 0.92 to 0.96 | above 0.96 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A probe trained on long sequences &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 2 you fitted the depth probe on the recurrent states of 96 length-16 sequences, and measured it on the last 16 positions of length-32 sequences ("OOD late").

**This question changes.** The probe's training data: 96 length-32 sequences instead (three training sets, seeds 4000, 4003 and 4004). It's still measured on the same last 16 positions of the same held-out length-32 sequences.

```diff
- probe_train_batch = generate_bracket_depth_task(96, 16, max_depth=3, seed=4000)
+ probe_train_batch = generate_bracket_depth_task(96, 32, max_depth=3, seed=s)   # s = 4000, 4003, 4004
```

**What is the probe's mean accuracy on those late positions?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.72 | 0.72 to 0.90 | 0.90 to 0.95 | above 0.95 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Counting to three &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Section 4 the negative-eigenvalue Mamba tracked parity, the count of 1s modulo 2, far beyond its training length.

**This question changes.** The task: the count of 1s modulo **3**, three states instead of two. We train the negative-eigenvalue Mamba on it at length 16 (300 steps, seeds 0, 1 and 2) and test it at length 64.

```diff
- states = tokens.cumsum(dim=-1) % 2
+ states = tokens.cumsum(dim=-1) % 3
```

**Does it track the count modulo 3 at length 64, with accuracy above 0.8 on every seed? Answer `yes` or `no`.**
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
    "Q1": "",  # "a" to "e"
    "Q2": "",  # a ranking such as "TRANSFORMER < MAMBA = NEGATIVE"
    "Q3": "",
    "Q4": "",
    "Q5": "",  # "yes" or "no"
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
    "Q1": Interval("d", points=3),
    "Q2": Ranking("MAMBA = TRANSFORMER < NEGATIVE"),
    "Q3": Interval("e", points=4),
    "Q4": Interval("c", points=4),
    "Q5": Word("no", points=3, choices=("yes", "no")),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: three times the training length</summary>

Accuracy at length 48 on three batches: **0.916, 0.917 and 0.919** (mean 0.917). In Section 2 it was 0.974 at length 16 and 0.933 at length 32.

**Answer: d.**

**The mental model.** Section 2's accuracy-by-position curve sagged slowly over the second half of the length-32 sequences; it didn't fall off a cliff at position 16. A model whose state drifts a little per step loses a little more over 48 positions than over 32, and most of the 48 positions are still early enough to be right. So the whole-sequence accuracy drops by about a point and a half, not to the majority line.

If you chose a or b, you expected the model to stop tracking beyond its training length. If you chose e, you expected no further drift beyond 32.
</details>

<details>
<summary>Reveal - Q2: parity at 256 tokens</summary>

Parity accuracy at length 256, seeds 0, 1 and 2: **Mamba 0.509, 0.508, 0.514** (mean 0.510), **Transformer 0.519, 0.522, 0.521** (mean 0.521), **negative-eigenvalue Mamba 0.910, 0.995, 0.986** (mean 0.964).

**Answer: MAMBA = TRANSFORMER < NEGATIVE.**

**The mental model.** The plain Mamba and the Transformer were already sliding towards 0.5 at 128 (0.52 and 0.54), because neither ever learned the flip; at 256 both are at chance and within 0.05 of each other. The negative-eigenvalue Mamba's solution is the flip itself, a transition near $-1$ on a 1 and near $+1$ on a 0, and that doesn't depend on the length. One seed loses a little (0.910): its solution is slightly less exact, and over 256 steps the small error per step adds up.

If you put the Transformer above the plain Mamba, you read its lead at 16 as a solution; at 256 it's gone.
</details>

<details>
<summary>Reveal - Q3: deeper brackets</summary>

Accuracy at length 16 with `max_depth=4`, seeds 0, 1 and 2: **0.996, 0.976 and 0.971** (mean 0.981). With `max_depth=3` it was 0.974.

**Answer: e.**

**The mental model.** Bracket depth is a counter: open adds one, close subtracts one. Section 4 showed that a Mamba learns a counter easily; one more state is one more value of the same counter, not a new kind of computation. The head simply reads five values off the state instead of four.

If you chose c or below, you expected each extra state to make the task much harder, as it would if the model had to memorize sequences rather than count.
</details>

<details>
<summary>Reveal - Q4: a probe trained on long sequences</summary>

Late-OOD probe accuracy with the probe fitted on length-32 states, three training sets: **0.848, 0.830 and 0.865** (mean 0.848). The probe fitted on length-16 states got 0.707 on the same positions, and the model itself 0.899.

**Answer: c.**

**The mental model.** Part 2 left two explanations for the late drop: the state drifts into a region the length-16 probe never saw, or the depth is coded there in a way no linear probe can read. Training on long sequences shows the probe sees those regions, and it recovers most of the gap (0.71 → 0.85), so most of the drop was the probe's training distribution. It still doesn't reach the model's 0.90, so the late-position code isn't quite the same linear code as the early one.

If you chose a or b, you thought the drop was the state's fault and a probe couldn't fix it. If you chose d or e, you expected a linear probe to match the model exactly once it saw the right positions.
</details>

<details>
<summary>Reveal - Q5: counting to three</summary>

Mod-3 accuracy of the negative-eigenvalue Mamba at length 64, seeds 0, 1 and 2: **0.395, 0.484 and 0.456** (mean 0.445). Chance is about a third.

**Answer: no.**

**The mental model.** Parity needs one move, a flip, and a transition of $-1$ is that move. Counting modulo 3 needs a state that cycles through three values and comes back: a rotation by a third of a turn. A real number in $(-1, 1)$ can only flip a sign or shrink, so no diagonal real transition can rotate. It takes complex eigenvalues (a 2D rotation per channel), which is what Mamba-3's complex-valued state adds. At length 16 a model can memorize part of the pattern, but it can't carry it to 64.

If you answered yes, you read the negative eigenvalue as a general counter rather than as exactly the one operation parity needs.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The key runs

The cell below reruns every quiz experiment from scratch, prints the numbers the Reveals quote, draws them in one figure and checks them against the key above. It takes about half a minute.

<details><summary>Help - how should I read this figure?</summary>

Each panel is one question. The dots are the individual seeds or batches, and the shaded bands are the answer intervals, with the correct one darker. Q2 shows the three models' parity accuracy at 256 tokens, and Q5 the mod-3 accuracy at length 64 with the 0.8 line the question asked about.
</details>

**What this quiz tested.**

- Q1: whether you read the Section 2 curve as slow drift (a little lower at 48 than at 32) rather than a cliff.
- Q2: whether the parity result is about the *range of the transition*, which doesn't depend on length.
- Q3: whether one more state makes depth meaningfully harder for a 160-step model.
- Q4: whether the late-OOD drop in Part 2 is the probe's fault (it never saw late positions) or the state's.
- Q5: whether a sign flip is a general counter. It isn't: a real transition in $(-1, 1)$ can flip, but counting modulo 3 needs a rotation by a third of a turn, which needs complex eigenvalues.

**Try it yourself - reproduce one result.** Change `Q5_LENGTH` in the key cell to 16 and rerun it: how much of the mod-3 failure is already there at the training length?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    key_runs = {}
    # Q1: the Section 2 model at length 48
    key_runs["Q1"] = [evaluate_tracker(model, seq_len=48, seed=s)[2] for s in (1, 2, 3)]
    # Q2: the sweep's parity models at length 256
    parity_make_batch = TASKS["parity"][0]
    parity_models = sweep["parity"][1]
    q2_names = {"MAMBA": "Mamba", "NEGATIVE": "Mamba, negative eigenvalues", "TRANSFORMER": "Transformer"}
    key_runs["Q2"] = {
        name: [accuracy_at_length(m, parity_make_batch, 256) for m in parity_models[kind]]
        for name, kind in q2_names.items()
    }
    # Q3: max_depth 4
    q3 = []
    for s in (0, 1, 2):
        deep_model, _ = train_state_tracker_cpu(steps=160, batch_size=64, seq_len=16, max_depth=4, seed=s)
        q3.append(evaluate_tracker(deep_model, seq_len=16, seed=1000, max_depth=4)[2])
    key_runs["Q3"] = q3
    # Q4: probe trained on length-32 states, scored on the late half of the held-out length-32 batch
    q4 = []
    for s in (4000, 4003, 4004):
        long_batch = generate_bracket_depth_task(96, 32, max_depth=3, seed=s)
        _, long_states = collect_recurrent_states(model, long_batch.tokens)
        long_probe = fit_state_probe(long_states, long_batch.states)
        q4.append(state_probe_accuracy(probe_ood_states, probe_ood_batch.states, long_probe, late_mask))
    key_runs["Q4"] = q4
    # Q5: count modulo 3 with the negative-eigenvalue Mamba
    Q5_LENGTH = 64

    def generate_mod3_task(batch, seq_len, seed):
        bits = generate_parity_task(batch, seq_len, seed=seed).tokens
        return StateTrackingBatch(tokens=bits, states=bits.cumsum(dim=-1) % 3, task="mod3", vocab={0: "0", 1: "1"})

    key_runs["Q5"] = [
        accuracy_at_length(
            train_on_task(build_model("Mamba, negative eigenvalues", 3, s), generate_mod3_task, seed=s),
            generate_mod3_task, Q5_LENGTH,
        )
        for s in (0, 1, 2)
    ]
    for question, values in key_runs.items():
        if isinstance(values, dict):
            print(question, {k: [round(v, 3) for v in vs] for k, vs in values.items()})
        else:
            print(question, [round(v, 3) for v in values], f"mean {sum(values) / len(values):.3f}")

if MAIN:
    def interval_letter(value, edges):
        return "abcde"[sum(value >= edge for edge in edges)]

    def mean(values):
        return sum(values) / len(values)

    QUIZ_EDGES = {"Q1": (0.60, 0.80, 0.88, 0.94), "Q3": (0.70, 0.85, 0.92, 0.96), "Q4": (0.60, 0.72, 0.90, 0.95)}
    measured_key = {question: interval_letter(mean(key_runs[question]), edges) for question, edges in QUIZ_EDGES.items()}
    measured_key["Q2"] = Ranking.from_values({k: mean(v) for k, v in key_runs["Q2"].items()}, eps=0.05).key_text
    measured_key["Q5"] = "yes" if min(key_runs["Q5"]) > 0.8 else "no"
    print("measured key:", measured_key)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
    for ax, question in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
        if question == "Q2":
            for x, (name, values) in enumerate(key_runs["Q2"].items()):
                ax.scatter([x] * len(values), values, color="#176b87")
            ax.set_xticks(range(3), list(key_runs["Q2"]), fontsize=7)
        else:
            ax.scatter(range(len(key_runs[question])), key_runs[question], color="#176b87")
            ax.set_xticks([])
        if question in QUIZ_EDGES:
            edges = (0.0, *QUIZ_EDGES[question], 1.0)
            for k in range(5):
                shade = 0.35 if "abcde"[k] == measured_key[question] else 0.08
                ax.axhspan(edges[k], edges[k + 1], color="#d1495b", alpha=shade)
        if question == "Q5":
            ax.axhline(0.8, color="#d1495b", linestyle="--")
        ax.set(title=question, ylim=(0.3, 1.02))
    fig.tight_layout()
    plt.show()

    for question, written in quiz.questions.items():
        points, _ = written.grade(measured_key[question])
        assert points == written.out_of, f"{question}: the key says {written.key_text}, the runs say {measured_key[question]}"
    print("The written key matches the key runs.")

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
## Bonus - anomaly hunting

Aggregate accuracy can hide systematic failure. Rank confident wrong predictions, retain
each exact prefix, and inspect an error heatmap by true depth and four-position bin.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - find confident OOD errors

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

<details><summary>Expected output</summary>

```text
All tests in `test_find_confident_errors_orders_real_mistakes` passed!
```

The top records should be real wrong predictions with confidence in descending order.
</details>

<details><summary>Help - common bug: ranking correct predictions as anomalies</summary>

Take `softmax`, select the maximum probability and prediction, mask to wrong positions,
sort confidence descending, and reconstruct each prefix from the input tokens.
</details>

<details><summary>Interpretation</summary>

Repeated off-by-one errors late in long sequences suggest accumulated state drift rather
than random guessing. Use the prefix and heatmap to propose a narrower follow-up test.
</details>

<details><summary>Worked formulation</summary>

```python
        def find_confident_errors(
    tokens: t.Tensor,
    labels: t.Tensor,
    logits: t.Tensor,
    *,
    k: int = 8,
) -> list[dict[str, object]]:
    """Return the most confident wrong OOD predictions with their exact prefixes."""

    probabilities = logits.softmax(dim=-1)
    confidence, predictions = probabilities.max(dim=-1)
    wrong = predictions.ne(labels)
    candidates = wrong.nonzero(as_tuple=False)
    if candidates.numel() == 0:
        return []
    scores = confidence[wrong]
    order = scores.argsort(descending=True)[:k]
    records: list[dict[str, object]] = []
    for candidate_index in order:
        batch_index, position = candidates[int(candidate_index)]
        prefix = "".join(
            "(" if int(token) == 1 else ")"
            for token in tokens[batch_index, : position + 1]
        )
        records.append(
            {
                "sequence": int(batch_index),
                "position": int(position),
                "prefix": prefix,
                "true_depth": int(labels[batch_index, position]),
                "predicted_depth": int(predictions[batch_index, position]),
                "confidence": float(confidence[batch_index, position]),
            }
        )
    return records

```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def find_confident_errors(
#     tokens: t.Tensor,
#     labels: t.Tensor,
#     logits: t.Tensor,
#     *,
#     k: int = 8,
# ) -> list[dict[str, object]]:
#     """Rank wrong predictions by confidence and retain the exact prefix."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def find_confident_errors(
    tokens: t.Tensor,
    labels: t.Tensor,
    logits: t.Tensor,
    *,
    k: int = 8,
) -> list[dict[str, object]]:
    """Return the most confident wrong OOD predictions with their exact prefixes."""

    probabilities = logits.softmax(dim=-1)
    confidence, predictions = probabilities.max(dim=-1)
    wrong = predictions.ne(labels)
    candidates = wrong.nonzero(as_tuple=False)
    if candidates.numel() == 0:
        return []
    scores = confidence[wrong]
    order = scores.argsort(descending=True)[:k]
    records: list[dict[str, object]] = []
    for candidate_index in order:
        batch_index, position = candidates[int(candidate_index)]
        prefix = "".join(
            "(" if int(token) == 1 else ")"
            for token in tokens[batch_index, : position + 1]
        )
        records.append(
            {
                "sequence": int(batch_index),
                "position": int(position),
                "prefix": prefix,
                "true_depth": int(labels[batch_index, position]),
                "predicted_depth": int(predictions[batch_index, position]),
                "confidence": float(confidence[batch_index, position]),
            }
        )
    return records
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** will the model's most confident mistakes be spread evenly over depths and positions, or bunched at particular depths late in the sequence?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_find_confident_errors_orders_real_mistakes(find_confident_errors)
if MAIN:
    anomalies = find_confident_errors(ood_batch.tokens, ood_batch.states, ood_logits, k=8)
if MAIN:
    for item in anomalies:
        print(
            f"seq={item['sequence']:>3} pos={item['position']:>2} "
            f"true={item['true_depth']} pred={item['predicted_depth']} "
            f"confidence={item['confidence']:.3f} prefix={item['prefix']}"
        )


def binned_error_rate(logits: t.Tensor, labels: t.Tensor, *, bin_width: int = 4) -> t.Tensor:
    predictions = logits.argmax(dim=-1)
    num_states = logits.shape[-1]
    num_bins = (labels.shape[1] + bin_width - 1) // bin_width
    rates = t.full((num_states, num_bins), float("nan"))
    for state in range(num_states):
        for bin_index in range(num_bins):
            start = bin_index * bin_width
            stop = min(labels.shape[1], start + bin_width)
            mask = labels[:, start:stop].eq(state)
            if mask.any():
                correct = predictions[:, start:stop].eq(labels[:, start:stop])
                rates[state, bin_index] = 1 - correct[mask].float().mean()
    return rates


if MAIN:
    error_heatmap = binned_error_rate(ood_logits, ood_batch.states)
if MAIN:
    fig, ax = plt.subplots(figsize=(9, 3.4))
if MAIN:
    image = ax.imshow(error_heatmap, aspect="auto", cmap="Reds", vmin=0, vmax=0.35)
if MAIN:
    ax.set(
        title="OOD error rate by true depth and position bin",
        xlabel="position bin (width 4)",
        ylabel="true depth",
        yticks=range(4),
        xticks=range(error_heatmap.shape[1]),
        xticklabels=[f"{4*i}-{4*i+3}" for i in range(error_heatmap.shape[1])],
    )
if MAIN:
    for row in range(error_heatmap.shape[0]):
        for col in range(error_heatmap.shape[1]):
            value = error_heatmap[row, col]
            if t.isfinite(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8)
if MAIN:
    fig.colorbar(image, ax=ax, label="error rate")
if MAIN:
    fig.tight_layout()
if MAIN:
    if SAVE_FIGURES:
        fig.savefig(assets_dir / "mamba_state_tracking_anomaly_heatmap.png", dpi=180, bbox_inches="tight")
if MAIN:
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## An open question: permutations

Parity is the group of two elements: flip or don't. The next step up is composing permutations of five objects (the group $S_5$): each token is a permutation, and the state is the product of all of them so far. No fixed-depth Transformer and no diagonal SSM, even with negative eigenvalues, can track it exactly at every length, because the group isn't commutative and a diagonal transition is. Mamba-style models with input-dependent *non-diagonal* transitions (products of Householder reflections, for example) can. If you want a project: generate the $S_5$ task, train the three models here, and see how far each gets at length 16. Then try a transition that is a reflection $I - 2vv^\top$ instead of a diagonal.

## What this lesson doesn't show

- These are exact toy tasks and one- or two-layer models trained for seconds. Nothing here shows that a pretrained Mamba or Transformer tracks state this way in language.
- The negative-eigenvalue Mamba is the idea behind Mamba-3-style state tracking, built on our 5.3 backbone. It isn't a Mamba-3 checkpoint, and Mamba-3 has other changes we don't build.
- The Transformer is small, trained briefly, with sinusoidal positions. Bigger Transformers, other position schemes or a scratchpad can do better on parity; the failure here is about this model at this size.
- The probe and the transplant use one trained Mamba and one seed. The probe's late-position drop and the transplant pair are single measurements, not averages.
- The transplant copies the whole first-layer state. It shows the cache is sufficient, not which coordinates hold the depth.

## Further reading

- Grazzi, Siems, Franke, Zela, Hutter and Pontil, [Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues](https://arxiv.org/abs/2411.12537) (2024): the $(-1, 1)$ transition used here, and why it gives parity but not $S_5$.
- Merrill, Petty and Sabharwal, [The Illusion of State in State-Space Models](https://arxiv.org/abs/2404.08819) (2024): why diagonal SSMs and Transformers can't track permutations.
- Gu and Dao, [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (2023).
- [5.3 Mamba from Scratch](https://learn.arena.education/chapter5_modern_architectures/03_mamba_from_scratch), which builds the recurrence used here, and [1.5.3 OthelloGPT](https://learn.arena.education/chapter1_transformer_interp/), where a probe and an intervention find a board state inside a Transformer.
'''
