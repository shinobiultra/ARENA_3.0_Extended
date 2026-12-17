# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One causal operator", "icon": "1-circle-fill", "subtitle": "(30%)"},
    {"title": "Blocks and caches", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Recall and scaling", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Released-model connection", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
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
# Introduction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One causal operator, written three ways: as a recurrence that carries a state from token to token, as an $L \times L$ matrix that looks exactly like masked attention, and as a chunked factorization that mixes the two.
You'll implement all three, and yours will agree to about $10^{-14}$: the recurrent and chunked outputs differ by $7 \times 10^{-15}$ in float64, and your version matches the paper's own reference code to $4 \times 10^{-16}$.

Then we'll ask whether the recurrent state *does* anything.
A tiny Mamba-2 trained to recall a bit written earlier in the sequence gets it right every time (1.000 on held-out sequences), while the same model with its state erased, a local convolution that can't see far enough back, and a model trained on shuffled labels all sit near 0.5.
We'll train an attention model and a Mamba-1 model of the same size on the same task and test all three on sequences up to 8 times longer than they were trained on. Before you see that comparison, you'll predict it.

Finally we load the released `state-spaces/mamba2-130m`, match its logits from your own code, and draw the "attention matrix" of a real SSM layer.

In this section you will:

- compute one operator as a recurrence, a semiseparable matrix and a chunked scan, and check that they agree;
- build the Mamba-2 block and its one-token cache;
- train Mamba-2, attention and Mamba-1 at equal size on delayed recall and test them at longer lengths (the signature result: recall against test length, with state-ablated, local-convolution and shuffled-label controls on the same axes);
- load the released 130M weights, match its logits, and draw the attention matrix of a real SSM layer.

**Prerequisites:** [1.1] Transformers from Scratch and [5.3] Mamba from Scratch.

**Setup.** The lesson runs on a laptop CPU in about a minute, and downloads about 0.5 GB (the 130M checkpoint). One optional Bonus cell compares your SSD with the official fused kernel.
It needs a CUDA GPU and `uv sync --extra cuda-kernels`, which builds `mamba-ssm` from source (about ten minutes, once, with the CUDA toolkit).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One causal operator

> ##### Learning Objectives
>
> - Derive stable causal segment sums and implement recurrent, quadratic and chunked SSD with state/gradient parity.

### 2️⃣ Blocks and caches

> ##### Learning Objectives
>
> - Build every residual-block and one-token cache method, then stack blocks into a token LM.

### 3️⃣ Recall and scaling

> ##### Learning Objectives
>
> - Interpret the delayed-recall intervention and negative controls.
> - Train equal-size Mamba-2, attention and Mamba-1 models on one task and compare how their recall changes with test length.
> - Separate working-set structure from educational CPU timing.

### 4️⃣ Released-model connection

> ##### Learning Objectives
>
> - Map every pinned release tensor and interpret layer/logit/token parity under the recorded arithmetic contract.
> - Build the semiseparable matrix of one real layer and head from its own parameters, and look at what kind of attention it is.

### 🎯 Held-out Quiz

Five predictions about runs you haven't seen, scored locally.

### ☆ Bonus

The anomaly hunt (padding, precision, chunk sizes), what this lesson doesn't show, and the optional fused-kernel check.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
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

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

if MAIN:
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

import matplotlib.pyplot as plt
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import Image, display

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

DIFFICULTY = 5
IMPORTANCE = 5
EXPECTED_RUNTIME = "about 3 minutes CPU for the complete solution path"
REQUIRES_GPU = True
REAL_MAMBA2_MODEL_ID = "state-spaces/mamba2-130m"
REAL_MAMBA2_REVISION = "3a5aea0c25d0fb43cc360e2c2aac82c26e3eed49"

if MAIN:
    t.set_num_threads(min(8, t.get_num_threads()))
if MAIN:
    t.set_grad_enabled(True)
if MAIN:
    t.set_float32_matmul_precision("highest")
if MAIN:
    print(f"PyTorch {t.__version__}; learner path = CPU")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One causal operator
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Cold open - one write, three views

Let a scalar state obey

$$h_t = a_t h_{t-1} + B_t x_t, \qquad y_t = C_t h_t.$$

Suppose `x = [2, 3, 5]`, `a = [0.9, 0.5, 0.25]`, and `B = C = 1`. The states are `[2, 4, 6]`. In matrix form, the same output is

$$
\begin{bmatrix}
1 & 0 & 0 \\
0.5 & 1 & 0 \\
0.125 & 0.25 & 1
\end{bmatrix}
\begin{bmatrix}2\\3\\5\end{bmatrix}.
$$

The key indexing fact is easy to get wrong: a write at source `s` is multiplied by transitions `s+1` through `t`, not by `a_s`. You will make that rule executable first.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 - stable segment sums

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `S[t,s] = sum(log_decay[s+1:t+1])`. Use `-inf` above the diagonal so exponentiation enforces causality. Do not compute this as a difference of cumulative sums.

<details><summary>Expected output</summary>

```text
All tests in `test_segment_sums_exact` passed!
```

</details>

<details><summary>Help - common bug</summary>

Repeat each transition down a matrix, zero everything outside the strict lower triangle, and cumulative-sum down the destination axis. The diagonal must stay zero.

</details>

<details><summary>Worked formulation</summary>

```python
def segment_sums(log_decay: t.Tensor) -> t.Tensor:
    """Return S[t, s] = sum(log_decay[s + 1 : t + 1]) for t >= s.

    Unlike a difference of cumulative sums, this construction does not
    subtract nearby large numbers. Entries above the diagonal are -inf so
    exponentiation produces a causal lower-triangular decay matrix.
    """

    if log_decay.ndim < 1:
        raise ValueError("log_decay must have a sequence axis")
    length = log_decay.shape[-1]
    repeated = log_decay.unsqueeze(-1).expand(*log_decay.shape, length)
    strict_lower = t.tril(
        t.ones(length, length, dtype=t.bool, device=log_decay.device),
        diagonal=-1,
    )
    contributions = repeated.masked_fill(~strict_lower, 0)
    sums = contributions.cumsum(dim=-2)
    causal = t.tril(
        t.ones(length, length, dtype=t.bool, device=log_decay.device)
    )
    return sums.masked_fill(~causal, -t.inf)

tests.test_segment_sums_exact(segment_sums)
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
For transitions [0.9, 0.5, 0.25], predict exp(S[2,0]), the diagonal, and the future entries. Explain why the source transition is excluded.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def segment_sums(log_decay: t.Tensor) -> t.Tensor:
    """Return S[t, s] = sum(log_decay[s + 1 : t + 1]) for t >= s.

    Unlike a difference of cumulative sums, this construction does not
    subtract nearby large numbers. Entries above the diagonal are -inf so
    exponentiation produces a causal lower-triangular decay matrix.
    """

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def segment_sums(log_decay: t.Tensor) -> t.Tensor:
    """Return S[t, s] = sum(log_decay[s + 1 : t + 1]) for t >= s.

    Unlike a difference of cumulative sums, this construction does not
    subtract nearby large numbers. Entries above the diagonal are -inf so
    exponentiation produces a causal lower-triangular decay matrix.
    """

    if log_decay.ndim < 1:
        raise ValueError("log_decay must have a sequence axis")
    length = log_decay.shape[-1]
    repeated = log_decay.unsqueeze(-1).expand(*log_decay.shape, length)
    strict_lower = t.tril(
        t.ones(length, length, dtype=t.bool, device=log_decay.device),
        diagonal=-1,
    )
    contributions = repeated.masked_fill(~strict_lower, 0)
    sums = contributions.cumsum(dim=-2)
    causal = t.tril(
        t.ones(length, length, dtype=t.bool, device=log_decay.device)
    )
    return sums.masked_fill(~causal, -t.inf)
# END SOLUTION

if MAIN:
    tests.test_segment_sums_exact(segment_sums)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 - the semiseparable attention-dual matrix

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Expand grouped `B/C` parameters over heads, then materialize `M[t,s] = C_t^T B_s exp(S[t,s])`. This is attention-like - `C` behaves like queries, `B` like keys, and `X` like values - but its causal mask is a structured product of scalar transitions.

<details><summary>Expected output</summary>

```text
All tests in `test_expand_grouped_parameters` passed!
All tests in `test_semiseparable_matrix_hand_oracle` passed!
```

</details>

<details><summary>Help - common bug</summary>

For four heads and two groups, the map is `[0,0,1,1]`, not `[0,1,0,1]`. Contract state dimension `N` only after expanding groups.

</details>

<details><summary>Worked formulation</summary>

```python
def expand_grouped_parameters(
    B: t.Tensor,
    C: t.Tensor,
    n_heads: int,
) -> tuple[t.Tensor, t.Tensor]:
    """Repeat each parameter group across its contiguous block of heads."""

    if B.shape != C.shape or B.ndim != 4:
        raise ValueError("B and C must both have shape [batch, length, groups, state]")
    n_groups = B.shape[2]
    if n_heads % n_groups != 0:
        raise ValueError("n_heads must be divisible by the number of groups")
    repeats = n_heads // n_groups
    return B.repeat_interleave(repeats, dim=2), C.repeat_interleave(repeats, dim=2)

def semiseparable_matrix(
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
) -> t.Tensor:
    """Materialize the causal SSD mixing matrix for every head.

    Shapes are log_decay [B, L, H], B/C [B, L, G, N], and output
    [B, H, L, L]. The matrix entry is C_t^T B_s times the product of
    transitions strictly after source s and through destination t.
    """

    if log_decay.ndim != 3:
        raise ValueError("log_decay must have shape [batch, length, heads]")
    B_heads, C_heads = expand_grouped_parameters(B, C, log_decay.shape[2])
    decay = segment_sums(log_decay.transpose(1, 2)).exp()
    content = t.einsum("bthn,bshn->bhts", C_heads, B_heads)
    return decay * content

tests.test_expand_grouped_parameters(expand_grouped_parameters)
tests.test_semiseparable_matrix_hand_oracle(semiseparable_matrix)
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict the group map for four heads/two groups and the full three-token mixing matrix with B=C=1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def expand_grouped_parameters(
    B: t.Tensor,
    C: t.Tensor,
    n_heads: int,
) -> tuple[t.Tensor, t.Tensor]:
    """Repeat each parameter group across its contiguous block of heads."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def expand_grouped_parameters(
    B: t.Tensor,
    C: t.Tensor,
    n_heads: int,
) -> tuple[t.Tensor, t.Tensor]:
    """Repeat each parameter group across its contiguous block of heads."""

    if B.shape != C.shape or B.ndim != 4:
        raise ValueError("B and C must both have shape [batch, length, groups, state]")
    n_groups = B.shape[2]
    if n_heads % n_groups != 0:
        raise ValueError("n_heads must be divisible by the number of groups")
    repeats = n_heads // n_groups
    return B.repeat_interleave(repeats, dim=2), C.repeat_interleave(repeats, dim=2)
# END SOLUTION

# EXERCISE
def semiseparable_matrix(
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
) -> t.Tensor:
    """Materialize the causal SSD mixing matrix for every head.

    Shapes are log_decay [B, L, H], B/C [B, L, G, N], and output
    [B, H, L, L]. The matrix entry is C_t^T B_s times the product of
    transitions strictly after source s and through destination t.
    """

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def semiseparable_matrix(
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
) -> t.Tensor:
    """Materialize the causal SSD mixing matrix for every head.

    Shapes are log_decay [B, L, H], B/C [B, L, G, N], and output
    [B, H, L, L]. The matrix entry is C_t^T B_s times the product of
    transitions strictly after source s and through destination t.
    """

    if log_decay.ndim != 3:
        raise ValueError("log_decay must have shape [batch, length, heads]")
    B_heads, C_heads = expand_grouped_parameters(B, C, log_decay.shape[2])
    decay = segment_sums(log_decay.transpose(1, 2)).exp()
    content = t.einsum("bthn,bshn->bhts", C_heads, B_heads)
    return decay * content
# END SOLUTION

if MAIN:
    tests.test_expand_grouped_parameters(expand_grouped_parameters)
if MAIN:
    tests.test_semiseparable_matrix_hand_oracle(semiseparable_matrix)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 - the recurrent ground-truth SSD

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement the recurrence literally with state shape `[batch, heads, head_dim, state_dim]`. Return every output and the final state. Add a `carry_scale` intervention so `0` removes
only information from earlier tokens.

<details><summary>Expected output</summary>

```text
All tests in `test_recurrent_ssd_hand_oracle` passed!
```

</details>

<details><summary>Help - common bug</summary>

At each token: decay the previous state, add the outer product `X_t B_t`, then contract with `C_t`. Read after write. The state-ablation control must still retain the current
write.

</details>

<details><summary>Worked formulation</summary>

```python
def ssd_recurrent(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    initial_state: t.Tensor | None = None,
    *,
    carry_scale: float = 1.0,
) -> tuple[t.Tensor, t.Tensor]:
    """Evaluate SSD as the literal recurrent state update.

    X has shape [B, L, H, P]. The state has shape [B, H, P, N]. Setting
    carry_scale to zero is a causal state-ablation control, not a different
    task: each token can still write and read its current contribution.
    """

    if X.ndim != 4 or log_decay.shape != X.shape[:3]:
        raise ValueError("X must be [batch, length, heads, head_dim]")
    B_heads, C_heads = expand_grouped_parameters(B, C, X.shape[2])
    expected_state = (X.shape[0], X.shape[2], X.shape[3], B.shape[-1])
    state = (
        X.new_zeros(expected_state)
        if initial_state is None
        else initial_state.to(device=X.device, dtype=X.dtype)
    )
    if state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}")
    outputs = []
    for position in range(X.shape[1]):
        transition = log_decay[:, position].exp()[..., None, None]
        write = t.einsum(
            "bhp,bhn->bhpn",
            X[:, position],
            B_heads[:, position],
        )
        state = float(carry_scale) * transition * state + write
        outputs.append(
            t.einsum("bhn,bhpn->bhp", C_heads[:, position], state)
        )
    return t.stack(outputs, dim=1), state

tests.test_recurrent_ssd_hand_oracle(ssd_recurrent)
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
For X=[2,3,5], transitions [0.9,0.5,0.25], B=C=1 and zero initial state, forecast every output and final state, both with normal carry and carry_scale=0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def ssd_recurrent(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    initial_state: t.Tensor | None = None,
    *,
    carry_scale: float = 1.0,
) -> tuple[t.Tensor, t.Tensor]:
    """Evaluate SSD as the literal recurrent state update.

    X has shape [B, L, H, P]. The state has shape [B, H, P, N]. Setting
    carry_scale to zero is a causal state-ablation control, not a different
    task: each token can still write and read its current contribution.
    """

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def ssd_recurrent(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    initial_state: t.Tensor | None = None,
    *,
    carry_scale: float = 1.0,
) -> tuple[t.Tensor, t.Tensor]:
    """Evaluate SSD as the literal recurrent state update.

    X has shape [B, L, H, P]. The state has shape [B, H, P, N]. Setting
    carry_scale to zero is a causal state-ablation control, not a different
    task: each token can still write and read its current contribution.
    """

    if X.ndim != 4 or log_decay.shape != X.shape[:3]:
        raise ValueError("X must be [batch, length, heads, head_dim]")
    B_heads, C_heads = expand_grouped_parameters(B, C, X.shape[2])
    expected_state = (X.shape[0], X.shape[2], X.shape[3], B.shape[-1])
    state = (
        X.new_zeros(expected_state)
        if initial_state is None
        else initial_state.to(device=X.device, dtype=X.dtype)
    )
    if state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}")
    outputs = []
    for position in range(X.shape[1]):
        transition = log_decay[:, position].exp()[..., None, None]
        write = t.einsum(
            "bhp,bhn->bhpn",
            X[:, position],
            B_heads[:, position],
        )
        state = float(carry_scale) * transition * state + write
        outputs.append(
            t.einsum("bhn,bhpn->bhp", C_heads[:, position], state)
        )
    return t.stack(outputs, dim=1), state
# END SOLUTION

if MAIN:
    tests.test_recurrent_ssd_hand_oracle(ssd_recurrent)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 - the quadratic dual form

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Use the semiseparable matrix to mix the value sequence with one contraction. Test it against the independently implemented recurrence and perturb a future token by 10,000 to test
causality.

<details><summary>Expected output</summary>

```text
All tests in `test_quadratic_ssd_parity_and_causality` passed!
```

</details>

<details><summary>Help - common bug</summary>

The mixing matrix is `[batch, heads, destination, source]`; `X` is `[batch, source, heads, head_dim]`. Name the einsum axes before writing it.

</details>

<details><summary>Worked formulation</summary>

```python
def ssd_quadratic(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
) -> t.Tensor:
    """Evaluate SSD through its full semiseparable attention-dual matrix."""

    mixing = semiseparable_matrix(log_decay, B, C)
    return t.einsum("bhts,bshp->bthp", mixing, X)

tests.test_quadratic_ssd_parity_and_causality(ssd_recurrent, ssd_quadratic)
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast recurrence/matrix error and whether changing the final input affects earlier outputs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def ssd_quadratic(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
) -> t.Tensor:
    """Evaluate SSD through its full semiseparable attention-dual matrix."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def ssd_quadratic(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
) -> t.Tensor:
    """Evaluate SSD through its full semiseparable attention-dual matrix."""

    mixing = semiseparable_matrix(log_decay, B, C)
    return t.einsum("bhts,bshp->bthp", mixing, X)
# END SOLUTION

if MAIN:
    tests.test_quadratic_ssd_parity_and_causality(ssd_recurrent, ssd_quadratic)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 - chunked SSD

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 45 minutes on this exercise.
> ```

Factor the full matrix into diagonal chunk blocks plus low-rank off-diagonal blocks. Compute local outputs, compress writes to chunk-boundary states, scan only those boundaries,
then expand incoming states inside each chunk.

<details><summary>Expected output</summary>

```text
All tests in `test_chunked_ssd_parity_state_and_gradients` passed!
All tests in `test_official_listing_one_parity` passed!
```

</details>

<details><summary>Help - common bug</summary>

There are two different decays: source-to-end-of-chunk for compressed writes, and start-of-chunk-to-destination for incoming states. Padding tokens need zero log-decay so they
preserve the final cache.

</details>

<details><summary>Worked formulation</summary>

```python
def ssd_chunked(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    chunk_size: int,
    initial_state: t.Tensor | None = None,
) -> tuple[t.Tensor, t.Tensor]:
    """Evaluate SSD using diagonal blocks plus low-rank boundary states.

    The only recurrent loop is over chunks. Work inside each chunk is a
    quadratic tensor contraction, exposing the semiseparable block structure
    used by the hardware-aware Mamba-2 algorithm.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if X.ndim != 4 or log_decay.shape != X.shape[:3]:
        raise ValueError("X must be [batch, length, heads, head_dim]")
    batch, original_length, n_heads, head_dim = X.shape
    B_heads, C_heads = expand_grouped_parameters(B, C, n_heads)
    d_state = B_heads.shape[-1]

    pad = (-original_length) % chunk_size
    if pad:
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, 0, 0, pad))
        B_heads = F.pad(B_heads, (0, 0, 0, 0, 0, pad))
        C_heads = F.pad(C_heads, (0, 0, 0, 0, 0, pad))

    length = X.shape[1]
    n_chunks = length // chunk_size
    Xc = X.reshape(batch, n_chunks, chunk_size, n_heads, head_dim)
    Bc = B_heads.reshape(batch, n_chunks, chunk_size, n_heads, d_state)
    Cc = C_heads.reshape(batch, n_chunks, chunk_size, n_heads, d_state)
    Ac = log_decay.reshape(batch, n_chunks, chunk_size, n_heads).permute(0, 3, 1, 2)
    A_prefix = Ac.cumsum(dim=-1)

    # Diagonal blocks: interactions whose source and destination share a chunk.
    intra_decay = segment_sums(Ac).exp()
    Y_diag = t.einsum(
        "bcqhn,bckhn,bhcqk,bckhp->bcqhp",
        Cc,
        Bc,
        intra_decay,
        Xc,
    )

    # Each chunk compresses all of its writes into one outgoing boundary state.
    decay_to_end = (A_prefix[..., -1:] - A_prefix).exp()
    chunk_writes = t.einsum(
        "bckhn,bhck,bckhp->bchpn",
        Bc,
        decay_to_end,
        Xc,
    )

    expected_state = (batch, n_heads, head_dim, d_state)
    state = (
        X.new_zeros(expected_state)
        if initial_state is None
        else initial_state.to(device=X.device, dtype=X.dtype)
    )
    if state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}")
    incoming_states = []
    for chunk in range(n_chunks):
        incoming_states.append(state)
        chunk_transition = A_prefix[:, :, chunk, -1].exp()[..., None, None]
        state = chunk_transition * state + chunk_writes[:, chunk]
    incoming = t.stack(incoming_states, dim=1)

    # Off-diagonal blocks: expand each incoming boundary state through its chunk.
    state_decay_out = A_prefix.exp()
    Y_off = t.einsum(
        "bcqhn,bchpn,bhcq->bcqhp",
        Cc,
        incoming,
        state_decay_out,
    )
    output = (Y_diag + Y_off).reshape(batch, length, n_heads, head_dim)
    return output[:, :original_length], state

tests.test_chunked_ssd_parity_state_and_gradients(ssd_recurrent, ssd_chunked)
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict whether Q=6 at L=19 can preserve both outputs and final state with nonzero initial cache. Identify what padding decay must do.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def ssd_chunked(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    chunk_size: int,
    initial_state: t.Tensor | None = None,
) -> tuple[t.Tensor, t.Tensor]:
    """Evaluate SSD using diagonal blocks plus low-rank boundary states.

    The only recurrent loop is over chunks. Work inside each chunk is a
    quadratic tensor contraction, exposing the semiseparable block structure
    used by the hardware-aware Mamba-2 algorithm.
    """

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def ssd_chunked(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    chunk_size: int,
    initial_state: t.Tensor | None = None,
) -> tuple[t.Tensor, t.Tensor]:
    """Evaluate SSD using diagonal blocks plus low-rank boundary states.

    The only recurrent loop is over chunks. Work inside each chunk is a
    quadratic tensor contraction, exposing the semiseparable block structure
    used by the hardware-aware Mamba-2 algorithm.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if X.ndim != 4 or log_decay.shape != X.shape[:3]:
        raise ValueError("X must be [batch, length, heads, head_dim]")
    batch, original_length, n_heads, head_dim = X.shape
    B_heads, C_heads = expand_grouped_parameters(B, C, n_heads)
    d_state = B_heads.shape[-1]

    pad = (-original_length) % chunk_size
    if pad:
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, 0, 0, pad))
        B_heads = F.pad(B_heads, (0, 0, 0, 0, 0, pad))
        C_heads = F.pad(C_heads, (0, 0, 0, 0, 0, pad))

    length = X.shape[1]
    n_chunks = length // chunk_size
    Xc = X.reshape(batch, n_chunks, chunk_size, n_heads, head_dim)
    Bc = B_heads.reshape(batch, n_chunks, chunk_size, n_heads, d_state)
    Cc = C_heads.reshape(batch, n_chunks, chunk_size, n_heads, d_state)
    Ac = log_decay.reshape(batch, n_chunks, chunk_size, n_heads).permute(0, 3, 1, 2)
    A_prefix = Ac.cumsum(dim=-1)

    # Diagonal blocks: interactions whose source and destination share a chunk.
    intra_decay = segment_sums(Ac).exp()
    Y_diag = t.einsum(
        "bcqhn,bckhn,bhcqk,bckhp->bcqhp",
        Cc,
        Bc,
        intra_decay,
        Xc,
    )

    # Each chunk compresses all of its writes into one outgoing boundary state.
    decay_to_end = (A_prefix[..., -1:] - A_prefix).exp()
    chunk_writes = t.einsum(
        "bckhn,bhck,bckhp->bchpn",
        Bc,
        decay_to_end,
        Xc,
    )

    expected_state = (batch, n_heads, head_dim, d_state)
    state = (
        X.new_zeros(expected_state)
        if initial_state is None
        else initial_state.to(device=X.device, dtype=X.dtype)
    )
    if state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}")
    incoming_states = []
    for chunk in range(n_chunks):
        incoming_states.append(state)
        chunk_transition = A_prefix[:, :, chunk, -1].exp()[..., None, None]
        state = chunk_transition * state + chunk_writes[:, chunk]
    incoming = t.stack(incoming_states, dim=1)

    # Off-diagonal blocks: expand each incoming boundary state through its chunk.
    state_decay_out = A_prefix.exp()
    Y_off = t.einsum(
        "bcqhn,bchpn,bhcq->bcqhp",
        Cc,
        incoming,
        state_decay_out,
    )
    output = (Y_diag + Y_off).reshape(batch, length, n_heads, head_dim)
    return output[:, :original_length], state
# END SOLUTION

if MAIN:
    tests.test_chunked_ssd_parity_state_and_gradients(ssd_recurrent, ssd_chunked)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Interpretation - what parity establishes</summary>

Agreement with the recurrence establishes mathematical correctness for the stated tensor contract. Agreement with the official repository's independent Listing 1 implementation
connects our notation and indexing to the released Mamba-2 code. It does **not** establish that this unfused educational Python is fast; that is a separate kernel claim tested on
CUDA.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast output and final-state parity against the independent official minimal implementation. Does this imply a fused-kernel speedup?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_ssd_inputs(
    *,
    length: int = 32,
    batch: int = 2,
    n_heads: int = 4,
    n_groups: int = 2,
    head_dim: int = 3,
    d_state: int = 5,
    seed: int = 0,
    dtype: t.dtype = t.float64,
    device: t.device | str = "cpu",
) -> tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
    generator = t.Generator().manual_seed(seed)
    X = t.randn(batch, length, n_heads, head_dim, generator=generator, dtype=dtype)
    log_decay = -0.02 - 0.3 * t.rand(
        batch, length, n_heads, generator=generator, dtype=dtype
    )
    B = t.randn(batch, length, n_groups, d_state, generator=generator, dtype=dtype)
    C = t.randn(batch, length, n_groups, d_state, generator=generator, dtype=dtype)
    return tuple(value.to(device) for value in (X, log_decay, B, C))

def official_ssd_reference_parity(
    *,
    length: int = 32,
    chunk_size: int = 8,
    device: t.device | str = "cpu",
) -> dict[str, float]:
    """Compare against Listing 1 of the official Mamba repository (the installed package, or its copy in utils.py)."""

    try:
        from mamba_ssm.modules.ssd_minimal import ssd_minimal_discrete
    except ImportError:  # CPU setup without the optional CUDA extra: the same file, copied into utils.py
        from part4_mamba2_ssd.utils import ssd_minimal_discrete

    X, A, B, C = make_ssd_inputs(
        length=length,
        batch=1,
        n_heads=4,
        n_groups=1,
        head_dim=3,
        d_state=5,
        device=device,
    )
    B_heads, C_heads = expand_grouped_parameters(B, C, X.shape[2])
    ours, ours_state = ssd_chunked(X, A, B_heads, C_heads, chunk_size)
    official, official_state = ssd_minimal_discrete(
        X,
        A,
        B_heads,
        C_heads,
        chunk_size,
    )
    return {
        "output_max_abs_diff": float((ours - official).abs().max()),
        "final_state_max_abs_diff": float((ours_state - official_state).abs().max()),
    }

if MAIN:
    print(official_ssd_reference_parity())
if MAIN:
    tests.test_official_listing_one_parity(official_ssd_reference_parity)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Blocks and caches
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 - a multi-head gated residual Mamba-2 block

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 45 minutes on this exercise.
> ```

Compose one input projection into `z/x/B/C/dt`, a causal depthwise convolution over `x/B/C`, grouped SSD heads, a learned skip `D`, RMS normalization, SiLU gate, output projection,
and residual connection.

<details><summary>Expected output</summary>

```text
All tests in `test_mamba2_block_shape_and_causality` passed!
```

</details>

<details><summary>Help - common bug</summary>

The convolution acts on `x/B/C`, not on `z` or `dt`. Reshape only `x` into heads; `B/C` retain group axes until SSD expands them. Keep continuous `A=-exp(A_log)` negative.

</details>

<details><summary>Worked formulation</summary>

```python
def causal_depthwise_conv1d(
    X: t.Tensor,
    weight: t.Tensor,
    bias: t.Tensor | None = None,
) -> t.Tensor:
    """Causal depthwise cross-correlation for [batch, length, channels]."""

    if X.ndim != 3 or weight.ndim != 2 or weight.shape[0] != X.shape[-1]:
        raise ValueError("X must be [B,L,C] and weight must be [C,kernel]")
    channels, kernel_size = weight.shape
    padded = F.pad(X.transpose(1, 2), (kernel_size - 1, 0))
    return F.conv1d(
        padded,
        weight[:, None],
        bias=bias,
        groups=channels,
    ).transpose(1, 2)

def rms_norm_gated(
    Y: t.Tensor,
    gate: t.Tensor,
    weight: t.Tensor,
    eps: float = 1e-5,
) -> t.Tensor:
    """RMS-normalize the SSD output, then apply a SiLU gate."""

    normalized = Y * t.rsqrt(Y.square().mean(dim=-1, keepdim=True) + eps)
    return normalized * weight * F.silu(gate)

@dataclass(frozen=True)
class Mamba2Config:
    d_model: int = 12
    d_state: int = 4
    d_conv: int = 3
    expand: int = 1
    head_dim: int = 3
    n_groups: int = 1
    chunk_size: int = 8

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def n_heads(self) -> int:
        if self.d_inner % self.head_dim:
            raise ValueError("expand*d_model must be divisible by head_dim")
        return self.d_inner // self.head_dim

@dataclass
class Mamba2Cache:
    conv_state: t.Tensor
    ssm_state: t.Tensor


class Mamba2BlockFromScratch(nn.Module):
    """A small, readable Mamba-2 residual block built around chunked SSD."""

    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.config = config
        h, p, g, n = (
            config.n_heads,
            config.head_dim,
            config.n_groups,
            config.d_state,
        )
        if h % g:
            raise ValueError("n_heads must be divisible by n_groups")
        projection_size = 2 * config.d_inner + 2 * g * n + h
        self.in_proj = nn.Linear(config.d_model, projection_size, bias=False)
        conv_channels = config.d_inner + 2 * g * n
        self.conv1d = nn.Conv1d(
            conv_channels,
            conv_channels,
            config.d_conv,
            groups=conv_channels,
        )
        self.dt_bias = nn.Parameter(t.full((h,), -2.5))
        self.A_log = nn.Parameter(t.linspace(0.0, math.log(4.0), h))
        self.D = nn.Parameter(t.ones(h))
        self.norm_weight = nn.Parameter(t.ones(config.d_inner))
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)

    def _project(self, U: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
        c = self.config
        projected = self.in_proj(U)
        return t.split(
            projected,
            [c.d_inner, c.d_inner + 2 * c.n_groups * c.d_state, c.n_heads],
            dim=-1,
        )

    def _mix_from_convolved(
        self,
        U: t.Tensor,
        Z: t.Tensor,
        XBC: t.Tensor,
        dt_logits: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, t.Tensor]:
        c = self.config
        X, B, C = t.split(
            XBC,
            [c.d_inner, c.n_groups * c.d_state, c.n_groups * c.d_state],
            dim=-1,
        )
        X = X.reshape(*X.shape[:2], c.n_heads, c.head_dim)
        B = B.reshape(*B.shape[:2], c.n_groups, c.d_state)
        C = C.reshape(*C.shape[:2], c.n_groups, c.d_state)
        dt = F.softplus(dt_logits + self.dt_bias)
        log_decay = dt * (-self.A_log.exp())
        if carry_scale == 1.0:
            Y, final_state = ssd_chunked(
                X * dt[..., None],
                log_decay,
                B,
                C,
                c.chunk_size,
            )
        else:
            Y, final_state = ssd_recurrent(
                X * dt[..., None],
                log_decay,
                B,
                C,
                carry_scale=carry_scale,
            )
        Y = Y + self.D[None, None, :, None] * X
        Y = Y.reshape(*Y.shape[:2], c.d_inner)
        mixed = rms_norm_gated(Y, Z, self.norm_weight)
        return U + self.out_proj(mixed), final_state

    def forward(
        self,
        U: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> t.Tensor:
        if U.ndim != 3 or U.shape[-1] != self.config.d_model:
            raise ValueError("U must have shape [batch, length, d_model]")
        Z, XBC, dt_logits = self._project(U)
        conv_weight = self.conv1d.weight[:, 0]
        XBC = F.silu(causal_depthwise_conv1d(XBC, conv_weight, self.conv1d.bias))
        output, _ = self._mix_from_convolved(
            U,
            Z,
            XBC,
            dt_logits,
            carry_scale=carry_scale,
        )
        return output

    def allocate_cache(
        self,
        batch_size: int,
        *,
        device: t.device | str,
        dtype: t.dtype,
    ) -> Mamba2Cache:
        c = self.config
        conv_channels = c.d_inner + 2 * c.n_groups * c.d_state
        return Mamba2Cache(
            conv_state=t.zeros(
                batch_size,
                conv_channels,
                c.d_conv,
                device=device,
                dtype=dtype,
            ),
            ssm_state=t.zeros(
                batch_size,
                c.n_heads,
                c.head_dim,
                c.d_state,
                device=device,
                dtype=dtype,
            ),
        )

    def step(
        self,
        U: t.Tensor,
        cache: Mamba2Cache,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, Mamba2Cache]:
        """Decode one token while updating convolution and SSM caches."""

        if U.ndim == 2:
            U = U[:, None]
        if U.ndim != 3 or U.shape[1] != 1:
            raise ValueError("step expects [batch, d_model] or [batch, 1, d_model]")
        c = self.config
        Z, XBC_raw, dt_logits = self._project(U)
        conv_state = t.cat(
            [cache.conv_state[..., 1:], XBC_raw[:, 0, :, None]],
            dim=-1,
        )
        conv_value = (
            conv_state * self.conv1d.weight[:, 0][None]
        ).sum(dim=-1) + self.conv1d.bias
        XBC = F.silu(conv_value[:, None])
        X, B, C = t.split(
            XBC,
            [c.d_inner, c.n_groups * c.d_state, c.n_groups * c.d_state],
            dim=-1,
        )
        X = X.reshape(U.shape[0], c.n_heads, c.head_dim)
        B = B.reshape(U.shape[0], c.n_groups, c.d_state)
        C = C.reshape(U.shape[0], c.n_groups, c.d_state)
        B_heads, C_heads = expand_grouped_parameters(B[:, None], C[:, None], c.n_heads)
        B_heads, C_heads = B_heads[:, 0], C_heads[:, 0]
        dt = F.softplus(dt_logits[:, 0] + self.dt_bias)
        transition = (dt * (-self.A_log.exp())).exp()[..., None, None]
        write = t.einsum("bhp,bhn->bhpn", X * dt[..., None], B_heads)
        ssm_state = float(carry_scale) * transition * cache.ssm_state + write
        Y = t.einsum("bhn,bhpn->bhp", C_heads, ssm_state)
        Y = Y + self.D[None, :, None] * X
        Y = Y.reshape(U.shape[0], 1, c.d_inner)
        mixed = rms_norm_gated(Y, Z, self.norm_weight)
        output = U + self.out_proj(mixed)
        return output, Mamba2Cache(conv_state=conv_state, ssm_state=ssm_state)

tests.test_mamba2_block_shape_and_causality(Mamba2BlockFromScratch, Mamba2Config)
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict the output shape and effect on earlier positions when the final input changes. Name which projections enter the convolution.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def causal_depthwise_conv1d(
    X: t.Tensor,
    weight: t.Tensor,
    bias: t.Tensor | None = None,
) -> t.Tensor:
    """Causal depthwise cross-correlation for [batch, length, channels]."""

    if X.ndim != 3 or weight.ndim != 2 or weight.shape[0] != X.shape[-1]:
        raise ValueError("X must be [B,L,C] and weight must be [C,kernel]")
    channels, kernel_size = weight.shape
    padded = F.pad(X.transpose(1, 2), (kernel_size - 1, 0))
    return F.conv1d(
        padded,
        weight[:, None],
        bias=bias,
        groups=channels,
    ).transpose(1, 2)

def rms_norm_gated(
    Y: t.Tensor,
    gate: t.Tensor,
    weight: t.Tensor,
    eps: float = 1e-5,
) -> t.Tensor:
    """RMS-normalize the SSD output, then apply a SiLU gate."""

    normalized = Y * t.rsqrt(Y.square().mean(dim=-1, keepdim=True) + eps)
    return normalized * weight * F.silu(gate)

@dataclass(frozen=True)
class Mamba2Config:
    d_model: int = 12
    d_state: int = 4
    d_conv: int = 3
    expand: int = 1
    head_dim: int = 3
    n_groups: int = 1
    chunk_size: int = 8

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def n_heads(self) -> int:
        if self.d_inner % self.head_dim:
            raise ValueError("expand*d_model must be divisible by head_dim")
        return self.d_inner // self.head_dim

@dataclass
class Mamba2Cache:
    conv_state: t.Tensor
    ssm_state: t.Tensor


# EXERCISE
class Mamba2BlockFromScratch(nn.Module):
    """A small, readable Mamba-2 residual block built around chunked SSD."""

    def __init__(self, config: Mamba2Config):
        raise NotImplementedError()

    def _project(self, U: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
        raise NotImplementedError()

    def _mix_from_convolved(
        self,
        U: t.Tensor,
        Z: t.Tensor,
        XBC: t.Tensor,
        dt_logits: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, t.Tensor]:
        raise NotImplementedError()

    def forward(
        self,
        U: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> t.Tensor:
        raise NotImplementedError()

    def allocate_cache(
        self,
        batch_size: int,
        *,
        device: t.device | str,
        dtype: t.dtype,
    ) -> Mamba2Cache:
        raise NotImplementedError()

    def step(
        self,
        U: t.Tensor,
        cache: Mamba2Cache,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, Mamba2Cache]:
        """Decode one token while updating convolution and SSM caches."""

        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class Mamba2BlockFromScratch(nn.Module):
    """A small, readable Mamba-2 residual block built around chunked SSD."""

    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.config = config
        h, p, g, n = (
            config.n_heads,
            config.head_dim,
            config.n_groups,
            config.d_state,
        )
        if h % g:
            raise ValueError("n_heads must be divisible by n_groups")
        projection_size = 2 * config.d_inner + 2 * g * n + h
        self.in_proj = nn.Linear(config.d_model, projection_size, bias=False)
        conv_channels = config.d_inner + 2 * g * n
        self.conv1d = nn.Conv1d(
            conv_channels,
            conv_channels,
            config.d_conv,
            groups=conv_channels,
        )
        self.dt_bias = nn.Parameter(t.full((h,), -2.5))
        self.A_log = nn.Parameter(t.linspace(0.0, math.log(4.0), h))
        self.D = nn.Parameter(t.ones(h))
        self.norm_weight = nn.Parameter(t.ones(config.d_inner))
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)

    def _project(self, U: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
        c = self.config
        projected = self.in_proj(U)
        return t.split(
            projected,
            [c.d_inner, c.d_inner + 2 * c.n_groups * c.d_state, c.n_heads],
            dim=-1,
        )

    def _mix_from_convolved(
        self,
        U: t.Tensor,
        Z: t.Tensor,
        XBC: t.Tensor,
        dt_logits: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, t.Tensor]:
        c = self.config
        X, B, C = t.split(
            XBC,
            [c.d_inner, c.n_groups * c.d_state, c.n_groups * c.d_state],
            dim=-1,
        )
        X = X.reshape(*X.shape[:2], c.n_heads, c.head_dim)
        B = B.reshape(*B.shape[:2], c.n_groups, c.d_state)
        C = C.reshape(*C.shape[:2], c.n_groups, c.d_state)
        dt = F.softplus(dt_logits + self.dt_bias)
        log_decay = dt * (-self.A_log.exp())
        if carry_scale == 1.0:
            Y, final_state = ssd_chunked(
                X * dt[..., None],
                log_decay,
                B,
                C,
                c.chunk_size,
            )
        else:
            Y, final_state = ssd_recurrent(
                X * dt[..., None],
                log_decay,
                B,
                C,
                carry_scale=carry_scale,
            )
        Y = Y + self.D[None, None, :, None] * X
        Y = Y.reshape(*Y.shape[:2], c.d_inner)
        mixed = rms_norm_gated(Y, Z, self.norm_weight)
        return U + self.out_proj(mixed), final_state

    def forward(
        self,
        U: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> t.Tensor:
        if U.ndim != 3 or U.shape[-1] != self.config.d_model:
            raise ValueError("U must have shape [batch, length, d_model]")
        Z, XBC, dt_logits = self._project(U)
        conv_weight = self.conv1d.weight[:, 0]
        XBC = F.silu(causal_depthwise_conv1d(XBC, conv_weight, self.conv1d.bias))
        output, _ = self._mix_from_convolved(
            U,
            Z,
            XBC,
            dt_logits,
            carry_scale=carry_scale,
        )
        return output

    def allocate_cache(
        self,
        batch_size: int,
        *,
        device: t.device | str,
        dtype: t.dtype,
    ) -> Mamba2Cache:
        c = self.config
        conv_channels = c.d_inner + 2 * c.n_groups * c.d_state
        return Mamba2Cache(
            conv_state=t.zeros(
                batch_size,
                conv_channels,
                c.d_conv,
                device=device,
                dtype=dtype,
            ),
            ssm_state=t.zeros(
                batch_size,
                c.n_heads,
                c.head_dim,
                c.d_state,
                device=device,
                dtype=dtype,
            ),
        )

    def step(
        self,
        U: t.Tensor,
        cache: Mamba2Cache,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, Mamba2Cache]:
        """Decode one token while updating convolution and SSM caches."""

        if U.ndim == 2:
            U = U[:, None]
        if U.ndim != 3 or U.shape[1] != 1:
            raise ValueError("step expects [batch, d_model] or [batch, 1, d_model]")
        c = self.config
        Z, XBC_raw, dt_logits = self._project(U)
        conv_state = t.cat(
            [cache.conv_state[..., 1:], XBC_raw[:, 0, :, None]],
            dim=-1,
        )
        conv_value = (
            conv_state * self.conv1d.weight[:, 0][None]
        ).sum(dim=-1) + self.conv1d.bias
        XBC = F.silu(conv_value[:, None])
        X, B, C = t.split(
            XBC,
            [c.d_inner, c.n_groups * c.d_state, c.n_groups * c.d_state],
            dim=-1,
        )
        X = X.reshape(U.shape[0], c.n_heads, c.head_dim)
        B = B.reshape(U.shape[0], c.n_groups, c.d_state)
        C = C.reshape(U.shape[0], c.n_groups, c.d_state)
        B_heads, C_heads = expand_grouped_parameters(B[:, None], C[:, None], c.n_heads)
        B_heads, C_heads = B_heads[:, 0], C_heads[:, 0]
        dt = F.softplus(dt_logits[:, 0] + self.dt_bias)
        transition = (dt * (-self.A_log.exp())).exp()[..., None, None]
        write = t.einsum("bhp,bhn->bhpn", X * dt[..., None], B_heads)
        ssm_state = float(carry_scale) * transition * cache.ssm_state + write
        Y = t.einsum("bhn,bhpn->bhp", C_heads, ssm_state)
        Y = Y + self.D[None, :, None] * X
        Y = Y.reshape(U.shape[0], 1, c.d_inner)
        mixed = rms_norm_gated(Y, Z, self.norm_weight)
        output = U + self.out_proj(mixed)
        return output, Mamba2Cache(conv_state=conv_state, ssm_state=ssm_state)
# END SOLUTION

if MAIN:
    tests.test_mamba2_block_shape_and_causality(Mamba2BlockFromScratch, Mamba2Config)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 - one-token cache decoding

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on this exercise.
> ```

Complete `allocate_cache` and `step` in your block. The convolution cache stores one kernel width of raw `x/B/C` projections; the SSD cache stores `[head, head_dim, state]`.
Compare every stepped output with a full-context pass.

<details><summary>Expected output</summary>

```text
All tests in `test_mamba2_step_cache_parity` passed!
```

</details>

<details><summary>Help - common bug</summary>

Append the current raw projected token before applying convolution weights. Update the SSM state once, then read it with the current `C`. A cache taken before the write creates a
one-token shift.

</details>

<details><summary>Worked formulation</summary>

```python
class Mamba2BlockFromScratch(nn.Module):
    """A small, readable Mamba-2 residual block built around chunked SSD."""

    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.config = config
        h, p, g, n = (
            config.n_heads,
            config.head_dim,
            config.n_groups,
            config.d_state,
        )
        if h % g:
            raise ValueError("n_heads must be divisible by n_groups")
        projection_size = 2 * config.d_inner + 2 * g * n + h
        self.in_proj = nn.Linear(config.d_model, projection_size, bias=False)
        conv_channels = config.d_inner + 2 * g * n
        self.conv1d = nn.Conv1d(
            conv_channels,
            conv_channels,
            config.d_conv,
            groups=conv_channels,
        )
        self.dt_bias = nn.Parameter(t.full((h,), -2.5))
        self.A_log = nn.Parameter(t.linspace(0.0, math.log(4.0), h))
        self.D = nn.Parameter(t.ones(h))
        self.norm_weight = nn.Parameter(t.ones(config.d_inner))
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)

    def _project(self, U: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
        c = self.config
        projected = self.in_proj(U)
        return t.split(
            projected,
            [c.d_inner, c.d_inner + 2 * c.n_groups * c.d_state, c.n_heads],
            dim=-1,
        )

    def _mix_from_convolved(
        self,
        U: t.Tensor,
        Z: t.Tensor,
        XBC: t.Tensor,
        dt_logits: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, t.Tensor]:
        c = self.config
        X, B, C = t.split(
            XBC,
            [c.d_inner, c.n_groups * c.d_state, c.n_groups * c.d_state],
            dim=-1,
        )
        X = X.reshape(*X.shape[:2], c.n_heads, c.head_dim)
        B = B.reshape(*B.shape[:2], c.n_groups, c.d_state)
        C = C.reshape(*C.shape[:2], c.n_groups, c.d_state)
        dt = F.softplus(dt_logits + self.dt_bias)
        log_decay = dt * (-self.A_log.exp())
        if carry_scale == 1.0:
            Y, final_state = ssd_chunked(
                X * dt[..., None],
                log_decay,
                B,
                C,
                c.chunk_size,
            )
        else:
            Y, final_state = ssd_recurrent(
                X * dt[..., None],
                log_decay,
                B,
                C,
                carry_scale=carry_scale,
            )
        Y = Y + self.D[None, None, :, None] * X
        Y = Y.reshape(*Y.shape[:2], c.d_inner)
        mixed = rms_norm_gated(Y, Z, self.norm_weight)
        return U + self.out_proj(mixed), final_state

    def forward(
        self,
        U: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> t.Tensor:
        if U.ndim != 3 or U.shape[-1] != self.config.d_model:
            raise ValueError("U must have shape [batch, length, d_model]")
        Z, XBC, dt_logits = self._project(U)
        conv_weight = self.conv1d.weight[:, 0]
        XBC = F.silu(causal_depthwise_conv1d(XBC, conv_weight, self.conv1d.bias))
        output, _ = self._mix_from_convolved(
            U,
            Z,
            XBC,
            dt_logits,
            carry_scale=carry_scale,
        )
        return output

    def allocate_cache(
        self,
        batch_size: int,
        *,
        device: t.device | str,
        dtype: t.dtype,
    ) -> Mamba2Cache:
        c = self.config
        conv_channels = c.d_inner + 2 * c.n_groups * c.d_state
        return Mamba2Cache(
            conv_state=t.zeros(
                batch_size,
                conv_channels,
                c.d_conv,
                device=device,
                dtype=dtype,
            ),
            ssm_state=t.zeros(
                batch_size,
                c.n_heads,
                c.head_dim,
                c.d_state,
                device=device,
                dtype=dtype,
            ),
        )

    def step(
        self,
        U: t.Tensor,
        cache: Mamba2Cache,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, Mamba2Cache]:
        """Decode one token while updating convolution and SSM caches."""

        if U.ndim == 2:
            U = U[:, None]
        if U.ndim != 3 or U.shape[1] != 1:
            raise ValueError("step expects [batch, d_model] or [batch, 1, d_model]")
        c = self.config
        Z, XBC_raw, dt_logits = self._project(U)
        conv_state = t.cat(
            [cache.conv_state[..., 1:], XBC_raw[:, 0, :, None]],
            dim=-1,
        )
        conv_value = (
            conv_state * self.conv1d.weight[:, 0][None]
        ).sum(dim=-1) + self.conv1d.bias
        XBC = F.silu(conv_value[:, None])
        X, B, C = t.split(
            XBC,
            [c.d_inner, c.n_groups * c.d_state, c.n_groups * c.d_state],
            dim=-1,
        )
        X = X.reshape(U.shape[0], c.n_heads, c.head_dim)
        B = B.reshape(U.shape[0], c.n_groups, c.d_state)
        C = C.reshape(U.shape[0], c.n_groups, c.d_state)
        B_heads, C_heads = expand_grouped_parameters(B[:, None], C[:, None], c.n_heads)
        B_heads, C_heads = B_heads[:, 0], C_heads[:, 0]
        dt = F.softplus(dt_logits[:, 0] + self.dt_bias)
        transition = (dt * (-self.A_log.exp())).exp()[..., None, None]
        write = t.einsum("bhp,bhn->bhpn", X * dt[..., None], B_heads)
        ssm_state = float(carry_scale) * transition * cache.ssm_state + write
        Y = t.einsum("bhn,bhpn->bhp", C_heads, ssm_state)
        Y = Y + self.D[None, :, None] * X
        Y = Y.reshape(U.shape[0], 1, c.d_inner)
        mixed = rms_norm_gated(Y, Z, self.norm_weight)
        output = U + self.out_proj(mixed)
        return output, Mamba2Cache(conv_state=conv_state, ssm_state=ssm_state)

tests.test_mamba2_step_cache_parity(Mamba2BlockFromScratch, Mamba2Config)
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast full-versus-step error and convolution/SSM cache shapes for two sequences and 19 tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_mamba2_step_cache_parity(Mamba2BlockFromScratch, Mamba2Config)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Recall and scaling
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A task where local computation cannot cheat

Each sequence writes a binary value at position 0, contains independent distractors, and asks for the value at the final READ token. Train at length 32 while the local baseline has
one convolution of width 3. The decisive intervention sets recurrent carry to zero while preserving current-token writes.

The supplied `LocalConvRecallModel`, generator, and evaluation code are visible below. They are experiment plumbing, not hidden implementations.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class LocalConvRecallModel(nn.Module):
    """A matched-width one-layer local baseline with no recurrent state."""

    def __init__(self, d_model: int = 12, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.input_proj = nn.Linear(4, d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size)
        self.readout = nn.Linear(d_model, 2)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        hidden = F.silu(self.input_proj(inputs))
        hidden = F.silu(
            F.conv1d(
                F.pad(hidden.transpose(1, 2), (self.kernel_size - 1, 0)),
                self.conv.weight,
                self.conv.bias,
            ).transpose(1, 2)
        )
        return self.readout(hidden[:, -1])

def make_delayed_recall_batch(
    batch_size: int,
    sequence_length: int,
    *,
    generator: t.Generator,
    device: t.device | str = "cpu",
    shuffled_labels: bool = False,
) -> tuple[t.Tensor, t.Tensor]:
    """Generate WRITE, distractor, READ sequences with exact binary labels."""

    if sequence_length < 8:
        raise ValueError("sequence_length must leave a real gap between WRITE and READ")
    labels = t.randint(0, 2, (batch_size,), generator=generator)
    inputs = 0.08 * t.randn(batch_size, sequence_length, 4, generator=generator)
    inputs[:, 0, 0] = labels.float().mul(2).sub(1)
    inputs[:, 0, 1] = 1.0
    inputs[:, -1, 2] = 1.0
    inputs[:, :, 3] = t.linspace(-1, 1, sequence_length)
    if shuffled_labels:
        labels = t.randint(0, 2, (batch_size,), generator=generator)
    return inputs.to(device), labels.to(device)

@t.inference_mode()
def evaluate_recall_model(
    model: nn.Module,
    *,
    sequence_length: int = 32,
    examples: int = 1024,
    seed: int = 100,
    carry_scale: float | None = None,
    device: t.device | str = "cpu",
) -> float:
    model.to(device).eval()
    generator = t.Generator().manual_seed(seed)
    inputs, labels = make_delayed_recall_batch(
        examples,
        sequence_length,
        generator=generator,
        device=device,
    )
    logits = (
        model(inputs, carry_scale=carry_scale)
        if carry_scale is not None
        else model(inputs)
    )
    return float(logits.argmax(dim=-1).eq(labels).float().mean())

@dataclass
class RecallExperiment:
    mamba_accuracy: float
    state_ablated_accuracy: float
    local_conv_accuracy: float
    shuffled_label_accuracy: float
    ood_length_accuracy: float
    mamba_losses: list[float]
    local_losses: list[float]
    shuffled_losses: list[float]

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_delayed_recall_batch_semantics(make_delayed_recall_batch)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 - train a tiny Mamba-2 mixer

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 45 minutes on this exercise.
> ```

Implement the compact `z/x/B/C/dt` mixer and the optimizer loop. Train the true-label Mamba-2 model, a matched local convolution, and the same Mamba-2 capacity on independently
shuffled labels.

<details><summary>Expected output</summary>

```text
Mamba-2 held-out accuracy >= 0.95
state ablation, local convolution, shuffled labels <= 0.65
```

</details>

<details><summary>Help - common bug</summary>

Initialize the continuous decay slowly enough to pass signal across 32 tokens (`A` around `-0.1` to `-0.3`, `dt` around `0.02`). Clip gradients, but do not inject the answer into
later positions.

</details>

<details><summary>Worked formulation</summary>

```python
class TinyMamba2RecallModel(nn.Module):
    """A compact Mamba-2 mixer for the delayed-recall training organism."""

    def __init__(self, config: Mamba2Config = Mamba2Config()):
        super().__init__()
        self.config = config
        self.n_heads = 2
        self.head_dim = 2
        self.d_inner = self.n_heads * self.head_dim
        self.d_state = 2
        self.n_groups = 1
        projection_size = 2 * self.d_inner + 2 * self.d_state + self.n_heads
        self.in_proj = nn.Linear(4, projection_size, bias=False)
        conv_channels = self.d_inner + 2 * self.d_state
        self.conv1d = nn.Conv1d(
            conv_channels,
            conv_channels,
            config.d_conv,
            groups=conv_channels,
        )
        self.dt_bias = nn.Parameter(t.full((self.n_heads,), -4.0))
        self.A_log = nn.Parameter(t.log(t.tensor([0.1, 0.3])))
        self.D = nn.Parameter(t.ones(self.n_heads))
        self.norm_weight = nn.Parameter(t.ones(self.d_inner))
        self.readout = nn.Linear(self.d_inner, 2)

    def forward(self, inputs: t.Tensor, *, carry_scale: float = 1.0) -> t.Tensor:
        projected = self.in_proj(inputs)
        Z, XBC, dt_logits = t.split(
            projected,
            [self.d_inner, self.d_inner + 2 * self.d_state, self.n_heads],
            dim=-1,
        )
        XBC = F.silu(
            causal_depthwise_conv1d(
                XBC,
                self.conv1d.weight[:, 0],
                self.conv1d.bias,
            )
        )
        X, B, C = t.split(
            XBC,
            [self.d_inner, self.d_state, self.d_state],
            dim=-1,
        )
        X = X.reshape(*X.shape[:2], self.n_heads, self.head_dim)
        B = B.reshape(*B.shape[:2], self.n_groups, self.d_state)
        C = C.reshape(*C.shape[:2], self.n_groups, self.d_state)
        dt = F.softplus(dt_logits + self.dt_bias)
        log_decay = dt * (-self.A_log.exp())
        if carry_scale == 1.0:
            Y, _ = ssd_chunked(
                X * dt[..., None],
                log_decay,
                B,
                C,
                self.config.chunk_size,
            )
        else:
            Y, _ = ssd_recurrent(
                X * dt[..., None],
                log_decay,
                B,
                C,
                carry_scale=carry_scale,
            )
        Y = Y + self.D[None, None, :, None] * X
        Y = rms_norm_gated(
            Y.flatten(2),
            Z,
            self.norm_weight,
        )
        return self.readout(Y[:, -1])


def train_recall_model(
    model: nn.Module,
    *,
    steps: int,
    sequence_length: int = 32,
    batch_size: int = 48,
    learning_rate: float = 1e-2,
    seed: int = 0,
    shuffled_labels: bool = False,
    device: t.device | str = "cpu",
) -> list[float]:
    """Train a sequence model on the generated delayed-recall distribution."""

    t.manual_seed(seed)
    model.to(device).train()
    optimizer = t.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    generator = t.Generator().manual_seed(seed + 1)
    losses = []
    for _ in range(steps):
        inputs, labels = make_delayed_recall_batch(
            batch_size,
            sequence_length,
            generator=generator,
            device=device,
            shuffled_labels=shuffled_labels,
        )
        logits = model(inputs)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def run_delayed_recall_experiment(
    *,
    steps: int = 100,
    sequence_length: int = 32,
    device: t.device | str = "cpu",
) -> RecallExperiment:
    """Train the Mamba-2 model and all three scientific controls."""

    t.manual_seed(0)
    config = Mamba2Config()
    mamba = TinyMamba2RecallModel(config)
    local = LocalConvRecallModel(config.d_model, config.d_conv)
    shuffled = TinyMamba2RecallModel(config)
    mamba_losses = train_recall_model(
        mamba,
        steps=steps,
        sequence_length=sequence_length,
        seed=0,
        device=device,
    )
    control_steps = steps
    local_losses = train_recall_model(
        local,
        steps=control_steps,
        sequence_length=sequence_length,
        seed=1,
        device=device,
    )
    shuffled_losses = train_recall_model(
        shuffled,
        steps=control_steps,
        sequence_length=sequence_length,
        seed=2,
        shuffled_labels=True,
        device=device,
    )
    return RecallExperiment(
        mamba_accuracy=evaluate_recall_model(mamba, sequence_length=sequence_length, device=device),
        state_ablated_accuracy=evaluate_recall_model(
            mamba,
            sequence_length=sequence_length,
            carry_scale=0.0,
            device=device,
        ),
        local_conv_accuracy=evaluate_recall_model(local, sequence_length=sequence_length, device=device),
        shuffled_label_accuracy=evaluate_recall_model(shuffled, sequence_length=sequence_length, device=device),
        ood_length_accuracy=evaluate_recall_model(
            mamba,
            sequence_length=2 * sequence_length,
            seed=101,
            device=device,
        ),
        mamba_losses=mamba_losses,
        local_losses=local_losses,
        shuffled_losses=shuffled_losses,
    )

tests.test_delayed_recall_batch_semantics(make_delayed_recall_batch)
tests.test_recall_training_updates_parameters(train_recall_model)
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before training, forecast held-out main, carry-ablated, width-3 local and shuffled-label accuracy at length 32. Explain which route can carry the WRITE bit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
class TinyMamba2RecallModel(nn.Module):
    """A compact Mamba-2 mixer for the delayed-recall training organism."""

    def __init__(self, config: Mamba2Config = Mamba2Config()):
        raise NotImplementedError()

    def forward(self, inputs: t.Tensor, *, carry_scale: float = 1.0) -> t.Tensor:
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class TinyMamba2RecallModel(nn.Module):
    """A compact Mamba-2 mixer for the delayed-recall training organism."""

    def __init__(self, config: Mamba2Config = Mamba2Config()):
        super().__init__()
        self.config = config
        self.n_heads = 2
        self.head_dim = 2
        self.d_inner = self.n_heads * self.head_dim
        self.d_state = 2
        self.n_groups = 1
        projection_size = 2 * self.d_inner + 2 * self.d_state + self.n_heads
        self.in_proj = nn.Linear(4, projection_size, bias=False)
        conv_channels = self.d_inner + 2 * self.d_state
        self.conv1d = nn.Conv1d(
            conv_channels,
            conv_channels,
            config.d_conv,
            groups=conv_channels,
        )
        self.dt_bias = nn.Parameter(t.full((self.n_heads,), -4.0))
        self.A_log = nn.Parameter(t.log(t.tensor([0.1, 0.3])))
        self.D = nn.Parameter(t.ones(self.n_heads))
        self.norm_weight = nn.Parameter(t.ones(self.d_inner))
        self.readout = nn.Linear(self.d_inner, 2)

    def forward(self, inputs: t.Tensor, *, carry_scale: float = 1.0) -> t.Tensor:
        projected = self.in_proj(inputs)
        Z, XBC, dt_logits = t.split(
            projected,
            [self.d_inner, self.d_inner + 2 * self.d_state, self.n_heads],
            dim=-1,
        )
        XBC = F.silu(
            causal_depthwise_conv1d(
                XBC,
                self.conv1d.weight[:, 0],
                self.conv1d.bias,
            )
        )
        X, B, C = t.split(
            XBC,
            [self.d_inner, self.d_state, self.d_state],
            dim=-1,
        )
        X = X.reshape(*X.shape[:2], self.n_heads, self.head_dim)
        B = B.reshape(*B.shape[:2], self.n_groups, self.d_state)
        C = C.reshape(*C.shape[:2], self.n_groups, self.d_state)
        dt = F.softplus(dt_logits + self.dt_bias)
        log_decay = dt * (-self.A_log.exp())
        if carry_scale == 1.0:
            Y, _ = ssd_chunked(
                X * dt[..., None],
                log_decay,
                B,
                C,
                self.config.chunk_size,
            )
        else:
            Y, _ = ssd_recurrent(
                X * dt[..., None],
                log_decay,
                B,
                C,
                carry_scale=carry_scale,
            )
        Y = Y + self.D[None, None, :, None] * X
        Y = rms_norm_gated(
            Y.flatten(2),
            Z,
            self.norm_weight,
        )
        return self.readout(Y[:, -1])
# END SOLUTION


# EXERCISE
def train_recall_model(
    model: nn.Module,
    *,
    steps: int,
    sequence_length: int = 32,
    batch_size: int = 48,
    learning_rate: float = 1e-2,
    seed: int = 0,
    shuffled_labels: bool = False,
    device: t.device | str = "cpu",
) -> list[float]:
    """Train a sequence model on the generated delayed-recall distribution."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def train_recall_model(
    model: nn.Module,
    *,
    steps: int,
    sequence_length: int = 32,
    batch_size: int = 48,
    learning_rate: float = 1e-2,
    seed: int = 0,
    shuffled_labels: bool = False,
    device: t.device | str = "cpu",
) -> list[float]:
    """Train a sequence model on the generated delayed-recall distribution."""

    t.manual_seed(seed)
    model.to(device).train()
    optimizer = t.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    generator = t.Generator().manual_seed(seed + 1)
    losses = []
    for _ in range(steps):
        inputs, labels = make_delayed_recall_batch(
            batch_size,
            sequence_length,
            generator=generator,
            device=device,
            shuffled_labels=shuffled_labels,
        )
        logits = model(inputs)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses
# END SOLUTION


# EXERCISE
def run_delayed_recall_experiment(
    *,
    steps: int = 100,
    sequence_length: int = 32,
    device: t.device | str = "cpu",
) -> RecallExperiment:
    """Train the Mamba-2 model and all three scientific controls."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def run_delayed_recall_experiment(
    *,
    steps: int = 100,
    sequence_length: int = 32,
    device: t.device | str = "cpu",
) -> RecallExperiment:
    """Train the Mamba-2 model and all three scientific controls."""

    t.manual_seed(0)
    config = Mamba2Config()
    mamba = TinyMamba2RecallModel(config)
    local = LocalConvRecallModel(config.d_model, config.d_conv)
    shuffled = TinyMamba2RecallModel(config)
    mamba_losses = train_recall_model(
        mamba,
        steps=steps,
        sequence_length=sequence_length,
        seed=0,
        device=device,
    )
    control_steps = steps
    local_losses = train_recall_model(
        local,
        steps=control_steps,
        sequence_length=sequence_length,
        seed=1,
        device=device,
    )
    shuffled_losses = train_recall_model(
        shuffled,
        steps=control_steps,
        sequence_length=sequence_length,
        seed=2,
        shuffled_labels=True,
        device=device,
    )
    return RecallExperiment(
        mamba_accuracy=evaluate_recall_model(mamba, sequence_length=sequence_length, device=device),
        state_ablated_accuracy=evaluate_recall_model(
            mamba,
            sequence_length=sequence_length,
            carry_scale=0.0,
            device=device,
        ),
        local_conv_accuracy=evaluate_recall_model(local, sequence_length=sequence_length, device=device),
        shuffled_label_accuracy=evaluate_recall_model(shuffled, sequence_length=sequence_length, device=device),
        ood_length_accuracy=evaluate_recall_model(
            mamba,
            sequence_length=2 * sequence_length,
            seed=101,
            device=device,
        ),
        mamba_losses=mamba_losses,
        local_losses=local_losses,
        shuffled_losses=shuffled_losses,
    )
# END SOLUTION

if MAIN:
    tests.test_delayed_recall_batch_semantics(make_delayed_recall_batch)
if MAIN:
    tests.test_recall_training_updates_parameters(train_recall_model)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_tiny_recall_carry_intervention(TinyMamba2RecallModel)
    tests.test_recall_orchestration(run_delayed_recall_experiment)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 - matched attention and Mamba-1 controls

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-30 minutes on this exercise.
> ```

So far Mamba-2 has only been compared with a model that cannot remember anything. A fair test needs rivals that can: a real causal-attention block and a Mamba-1 block, each close to
the Mamba-2 block's parameter count (within ten percent), so the comparison is about the architecture and not about size.

Implement `TinyCausalAttentionControl` (pre-norm, one `qkv` projection, causal softmax, an output projection, a residual connection), `TinyMamba1Control` (a Mamba-1-style block whose
transition depends on the channel, with a Python loop over positions) and `parameter_matched_control_counts`, which returns the parameter count of each block. Both blocks map
`[batch, length, 12]` to the same shape.

<details><summary>Hint</summary>

Count every trainable tensor, biases included. For attention, use `d_model=12` and four heads of width 3. For Mamba-1, the transition decay at position `t` is
`exp(-A * dt_t)` with a different `A` for each channel and state coordinate; the state update is `decay * state + dt_t * x_t * B_t`, and the output is `state @ C_t`.

</details>

<details><summary>Expected output</summary>

```text
parameter counts: Mamba-2 680, attention 624, Mamba-1 684
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
class TinyCausalAttentionControl(nn.Module):
    """A real Transformer-style causal block near the learner Mamba-2 parameter count."""

    def __init__(self, d_model: int = 12, n_heads: int = 4):
        raise NotImplementedError()

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class TinyCausalAttentionControl(nn.Module):
    """A real Transformer-style causal block near the learner Mamba-2 parameter count."""

    def __init__(self, d_model: int = 12, n_heads: int = 4):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("n_heads must divide d_model")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        batch, length, d_model = inputs.shape
        q, k, v = self.qkv(self.norm(inputs)).chunk(3, dim=-1)
        q, k, v = [
            value.reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
            for value in (q, k, v)
        ]
        scores = t.einsum("bhtp,bhsp->bhts", q, k) / math.sqrt(self.head_dim)
        future = t.triu(t.ones(length, length, dtype=t.bool, device=inputs.device), diagonal=1)
        pattern = scores.masked_fill(future, -t.inf).softmax(dim=-1)
        values = t.einsum("bhts,bhsp->bhtp", pattern, v)
        values = values.transpose(1, 2).reshape(batch, length, d_model)
        return inputs + self.out_proj(values)
# END SOLUTION


# EXERCISE
class TinyMamba1Control(nn.Module):
    """A runnable Mamba-1-style block with channel-dependent transitions."""

    def __init__(self, d_model: int = 12, d_state: int = 4, d_conv: int = 3):
        raise NotImplementedError()

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class TinyMamba1Control(nn.Module):
    """A runnable Mamba-1-style block with channel-dependent transitions."""

    def __init__(self, d_model: int = 12, d_state: int = 4, d_conv: int = 3):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.norm = nn.RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.conv1d = nn.Conv1d(d_model, d_model, d_conv, groups=d_model, bias=True)
        self.x_proj = nn.Linear(d_model, 1 + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(1, d_model, bias=True)
        self.A_log = nn.Parameter(t.arange(1, d_state + 1).float().log().repeat(d_model, 1))
        self.D = nn.Parameter(t.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        X, gate = self.in_proj(self.norm(inputs)).chunk(2, dim=-1)
        X = F.silu(causal_depthwise_conv1d(X, self.conv1d.weight[:, 0], self.conv1d.bias))
        raw_dt, B, C = self.x_proj(X).split([1, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(raw_dt))
        state = X.new_zeros(X.shape[0], self.d_model, self.d_state)
        outputs = []
        for position in range(X.shape[1]):
            decay = (-self.A_log.exp()[None] * dt[:, position, :, None]).exp()
            state = decay * state + X[:, position, :, None] * dt[:, position, :, None] * B[:, position, None]
            outputs.append((state * C[:, position, None]).sum(dim=-1))
        mixed = t.stack(outputs, dim=1) + self.D * X
        return inputs + self.out_proj(mixed * F.silu(gate))
# END SOLUTION


# EXERCISE
def parameter_matched_control_counts() -> dict[str, int]:
    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def parameter_matched_control_counts() -> dict[str, int]:
    modules = {
        "Mamba-2": Mamba2BlockFromScratch(Mamba2Config()),
        "causal attention": TinyCausalAttentionControl(),
        "Mamba-1": TinyMamba1Control(),
    }
    return {
        name: sum(parameter.numel() for parameter in module.parameters())
        for name, module in modules.items()
    }
# END SOLUTION

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    counts = parameter_matched_control_counts()
    print("parameter-matched controls:", counts)
    assert max(abs(value - counts["Mamba-2"]) / counts["Mamba-2"] for value in counts.values()) < .10

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 10 - train all three and test at longer lengths

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

The three blocks become classifiers on the delayed-recall task through a small shared wrapper (`BlockRecallModel`: a linear layer that lifts the 4 input features to 12, the block, and a
linear readout on the last position). `slow_memory_init` gives every recurrent block the same slow starting decay that the tiny Mamba-2 mixer used in Exercise 8, so each one starts
able to carry a bit across 32 tokens. Attention needs no such help.

Write `length_generalization(models, lengths, ...)`. For every architecture it builds a fresh model for each seed (the argument `models` maps a name to a function that builds one), trains it with `train_recall_model`
at `train_length`, and measures accuracy at every length in `lengths` with `evaluate_recall_model`. It returns, per name, the **mean**, **min** and **max** accuracy over seeds, one value per length.

<details><summary>Hint</summary>

Stack the per-seed accuracy lists into a `[seeds, lengths]` tensor and reduce over dimension 0. Call `t.manual_seed(seed)` before building the model, so the seeds differ.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class BlockRecallModel(nn.Module):
    """Lift the 4 input features to d_model, apply one sequence-mixing block, read out the last position."""

    def __init__(self, block: nn.Module, d_model: int = 12):
        super().__init__()
        self.input_proj = nn.Linear(4, d_model)
        self.block = block
        self.readout = nn.Linear(d_model, 2)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        return self.readout(self.block(self.input_proj(inputs))[:, -1])


@t.no_grad()
def slow_memory_init(block: nn.Module) -> nn.Module:
    """Start a recurrent block with slow decay (small dt, small A), so a bit written at position 0 survives 32 steps."""

    if hasattr(block, "dt_bias"):  # Mamba-2: one scalar transition per head
        block.dt_bias.fill_(-4.0)
        block.A_log.copy_(t.log(t.linspace(0.1, 0.3, block.A_log.numel())))
    if hasattr(block, "dt_proj"):  # Mamba-1: one transition per channel and state coordinate
        block.dt_proj.bias.fill_(-4.0)
        block.dt_proj.weight.mul_(0.1)
        block.A_log.copy_(t.log(t.linspace(0.1, 0.5, block.A_log.shape[1])).repeat(block.A_log.shape[0], 1))
    return block


def make_recall_models() -> dict[str, Any]:
    """Name -> function that builds one fresh classifier of each architecture."""

    return {
        "Mamba-2": lambda: BlockRecallModel(slow_memory_init(Mamba2BlockFromScratch(Mamba2Config()))),
        "attention": lambda: BlockRecallModel(TinyCausalAttentionControl()),
        "Mamba-1": lambda: BlockRecallModel(slow_memory_init(TinyMamba1Control())),
    }

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def length_generalization(
    models: dict[str, Any],
    lengths: Iterable[int] = (16, 32, 64, 128, 256),
    *,
    seeds: Iterable[int] = (0, 1, 2),
    steps: int = 150,
    train_length: int = 32,
    examples: int = 512,
    device: t.device | str = "cpu",
) -> dict[str, dict[str, list[float]]]:
    """Train each architecture at `train_length` for every seed; return mean/min/max accuracy per test length."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def length_generalization(
    models: dict[str, Any],
    lengths: Iterable[int] = (16, 32, 64, 128, 256),
    *,
    seeds: Iterable[int] = (0, 1, 2),
    steps: int = 150,
    train_length: int = 32,
    examples: int = 512,
    device: t.device | str = "cpu",
) -> dict[str, dict[str, list[float]]]:
    """Train each architecture at `train_length` for every seed; return mean/min/max accuracy per test length."""

    lengths, seeds = list(lengths), list(seeds)
    results = {}
    for name, build in models.items():
        per_seed = []
        for seed in seeds:
            t.manual_seed(seed)
            model = build()
            train_recall_model(model, steps=steps, sequence_length=train_length, seed=seed, device=device)
            per_seed.append(
                [
                    evaluate_recall_model(model, sequence_length=length, examples=examples, device=device)
                    for length in lengths
                ]
            )
        accuracy = t.tensor(per_seed)
        results[name] = {
            "mean": accuracy.mean(0).tolist(),
            "min": accuracy.min(0).values.tolist(),
            "max": accuracy.max(0).values.tolist(),
        }
    return results
# END SOLUTION

if MAIN:
    tests.test_length_generalization(length_generalization)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Which architecture still recalls at length 256?

All three are trained only at length 32. The Mamba-2 and Mamba-1 blocks carry the bit in a state that decays a little at every step; the attention block looks the bit up directly. Decide which of
the three (or which two) will still be above chance at 256, and whether any will drop before then. The run takes about 10 seconds.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_length_figure(
    sweep: dict[str, dict[str, list[float]]],
    lengths: list[int],
    controls: RecallExperiment,
    output_path: str | Path,
) -> Path:
    """Recall against test length: mean line and seed range per architecture, with the failing controls on the same axes."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    colors = {"Mamba-2": "#2a9d8f", "attention": "#e76f51", "Mamba-1": "#6d597a"}
    for name, row in sweep.items():
        axis.plot(lengths, row["mean"], "o-", color=colors[name], label=f"{name} (mean of seeds)")
        axis.fill_between(lengths, row["min"], row["max"], color=colors[name], alpha=0.18)
    control_values = {
        "state-ablated Mamba-2": (controls.state_ablated_accuracy, "#d1495b"),
        "local convolution": (controls.local_conv_accuracy, "#b08900"),
        "shuffled labels": (controls.shuffled_label_accuracy, "#6c757d"),
    }
    for name, (value, color) in control_values.items():
        axis.plot([lengths[0], lengths[-1]], [value, value], linestyle=":", color=color, linewidth=1.8, label=f"control: {name} ({value:.2f})")
    axis.axvline(32, color="#333333", linestyle="--", linewidth=1, label="training length")
    axis.set_xscale("log", base=2)
    axis.set_xticks(lengths, [str(length) for length in lengths])
    axis.set_ylim(0.4, 1.05)
    axis.set_xlabel("test sequence length (trained at 32)")
    axis.set_ylabel("held-out recall accuracy")
    axis.set_title("Recall against test length: bands show the range over 3 seeds")
    axis.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    sweep_lengths = [16, 32, 64, 128, 256]
    start_time = time.perf_counter()
    sweep = length_generalization(make_recall_models(), sweep_lengths)
    sweep_seconds = time.perf_counter() - start_time
    controls_at_32 = run_delayed_recall_experiment(steps=100)
    print(f"{'length':>14s}" + "".join(f"{length:>8d}" for length in sweep_lengths))
    for name, row in sweep.items():
        print(f"{name:>14s}" + "".join(f"{value:8.2f}" for value in row["mean"]) + "   (mean)")
        print(f"{'':>14s}" + "".join(f"{lo:4.2f}-{hi:<3.2f}" for lo, hi in zip(row["min"], row["max"])) + "   (min-max)")
    print(
        f"controls at length 32: state-ablated {controls_at_32.state_ablated_accuracy:.2f}, "
        f"local conv {controls_at_32.local_conv_accuracy:.2f}, shuffled labels {controls_at_32.shuffled_label_accuracy:.2f}"
    )
    print(f"sweep took {sweep_seconds:.0f} s on CPU")
    length_figure_path = root_dir / "chapter5_modern_architectures/exercises/part4_mamba2_ssd/media/mamba2_length_generalization.png"
    make_length_figure(sweep, sweep_lengths, controls_at_32, length_figure_path)
    display(Image(filename=str(length_figure_path)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/mamba2_length_generalization.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

In the run we saved, attention scores 1.00 at every length, on all three seeds. That is not a statement about Transformers in general: the WRITE token carries a marker feature that attention can match directly, and nothing
decays with distance. The two recurrent models have to hold the bit in a state that fades a little at every step, so their accuracy depends on how slowly each seed's learned decay forgets.

Mamba-2 reaches 1.00 at lengths 16 and 32 on every seed. At 64 the mean falls to about 0.95 (seeds from 0.86 to 1.00), and at 128 and 256 it is about 0.67: one seed still recalls perfectly, the other two are at chance. Mamba-1 is
less reliable even at the training length: one seed never learned the task (0.50 at 32) and the best seed is at chance by 128. The three dotted controls (state-ablated, local convolution, shuffled labels) sit at 0.51-0.52 at length 32, so
everything above them on the plot is real recall.

The seed bands are the point of the figure. Two seeds trained the same way end up with different decay, and that alone decides how far recall extends. Do not read "Mamba-2 beats Mamba-1" from three seeds; read "recurrent recall generalizes
exactly as far as the learned decay allows".

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 11 - measure scaling and assemble the evidence

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Time all three educational paths on increasing lengths. Also compute the exact bytes occupied by the full `L x L` decay matrix and the chunk-local `L x Q` blocks. Then generate the
signature figure from live results.

<details><summary>Expected output</summary>

```text
three parity errors below 1e-11; Mamba-2 accuracy above 0.95; controls near chance; scaling figure displayed
```

</details>

<details><summary>Help - common bug</summary>

Time repeated inference-mode calls and report the median. Label these as educational CPU timings: a Python recurrent loop and unfused chunked contractions are not claims about the
official fused CUDA kernel.

</details>

<details><summary>Worked formulation</summary>

```python
@dataclass
class ScalingResult:
    lengths: list[int]
    recurrent_ms: list[float]
    quadratic_ms: list[float]
    chunked_ms: list[float]
    quadratic_matrix_mb: list[float]
    chunk_local_matrix_mb: list[float]

def _median_runtime_ms(
    function: Any,
    repeats: int,
    device: t.device | str,
) -> float:
    function()
    if t.device(device).type == "cuda":
        t.cuda.synchronize(t.device(device))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        if t.device(device).type == "cuda":
            t.cuda.synchronize(t.device(device))
        samples.append((time.perf_counter() - start) * 1000)
    return float(t.tensor(samples).median())

def measure_ssd_scaling(
    lengths: Iterable[int] = (32, 64, 128, 256),
    *,
    chunk_size: int = 16,
    repeats: int = 3,
    device: t.device | str = "cpu",
) -> ScalingResult:
    """Measure wall time and exact sizes of the dominant decay matrices."""

    lengths = list(lengths)
    recurrent_ms, quadratic_ms, chunked_ms = [], [], []
    quadratic_mb, chunk_mb = [], []
    for length in lengths:
        X, A, B, C = make_ssd_inputs(
            length=length,
            batch=1,
            n_heads=2,
            n_groups=1,
            head_dim=4,
            d_state=4,
            dtype=t.float32,
            device=device,
        )
        with t.inference_mode():
            recurrent_ms.append(
                _median_runtime_ms(
                    lambda: ssd_recurrent(X, A, B, C), repeats, device
                )
            )
            quadratic_ms.append(
                _median_runtime_ms(
                    lambda: ssd_quadratic(X, A, B, C), repeats, device
                )
            )
            chunked_ms.append(
                _median_runtime_ms(
                    lambda: ssd_chunked(X, A, B, C, chunk_size),
                    repeats,
                    device,
                )
            )
        bytes_per = X.element_size()
        quadratic_mb.append(1 * 2 * length * length * bytes_per / 2**20)
        padded = math.ceil(length / chunk_size) * chunk_size
        chunk_mb.append(1 * 2 * padded * chunk_size * bytes_per / 2**20)
    return ScalingResult(
        lengths,
        recurrent_ms,
        quadratic_ms,
        chunked_ms,
        quadratic_mb,
        chunk_mb,
    )

def exact_parity_metrics(
    *,
    length: int = 48,
    chunk_size: int = 8,
    device: t.device | str = "cpu",
) -> dict[str, float]:
    X, A, B, C = make_ssd_inputs(length=length, device=device)
    recurrent, recurrent_state = ssd_recurrent(X, A, B, C)
    quadratic = ssd_quadratic(X, A, B, C)
    chunked, chunked_state = ssd_chunked(X, A, B, C, chunk_size)
    return {
        "recurrent_quadratic_max_abs_diff": float((recurrent - quadratic).abs().max()),
        "recurrent_chunked_max_abs_diff": float((recurrent - chunked).abs().max()),
        "final_state_max_abs_diff": float((recurrent_state - chunked_state).abs().max()),
    }


def make_signature_figure(
    parity: dict[str, float],
    official_parity: dict[str, float],
    recall: RecallExperiment,
    scaling: ScalingResult,
    output_path: str | Path,
) -> Path:
    """Render the learner-facing evidence, controls, and scaling in one figure."""

    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    figure.patch.set_facecolor("#f7f7f5")
    for axis in axes.flat:
        axis.set_facecolor("#ffffff")
        axis.grid(axis="y", color="#d9d9d4", linewidth=0.8, alpha=0.65)

    errors = [
        parity["recurrent_quadratic_max_abs_diff"],
        parity["recurrent_chunked_max_abs_diff"],
        official_parity["output_max_abs_diff"],
    ]
    labels = ["recurrent vs\nquadratic", "recurrent vs\nchunked", "chunked vs\nofficial"]
    axes[0, 0].bar(labels, errors, color=["#2a6f97", "#2a9d8f", "#6d597a"])
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("max absolute error (float64)")
    axes[0, 0].set_title("A  One operator, three factorizations")
    axes[0, 0].set_ylim(min(errors) * 0.7, max(errors) * 2.2)
    for index, value in enumerate(errors):
        axes[0, 0].annotate(
            f"{value:.1e}",
            (index, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    accuracy_labels = ["Mamba-2\nSSD", "state\nablated", "local\nconv", "shuffled\nlabels", "2x length\nOOD"]
    accuracies = [
        recall.mamba_accuracy,
        recall.state_ablated_accuracy,
        recall.local_conv_accuracy,
        recall.shuffled_label_accuracy,
        recall.ood_length_accuracy,
    ]
    axes[0, 1].bar(
        accuracy_labels,
        accuracies,
        color=["#2a9d8f", "#d1495b", "#e9c46a", "#8d99ae", "#2a6f97"],
    )
    axes[0, 1].axhline(0.5, color="#333333", linestyle="--", linewidth=1, label="chance")
    axes[0, 1].set_ylim(0, 1.08)
    axes[0, 1].set_ylabel("held-out accuracy")
    axes[0, 1].set_title("B  Recurrent state carries the delayed bit")
    axes[0, 1].legend(frameon=False, loc="upper right")
    for index, value in enumerate(accuracies):
        axes[0, 1].text(index, value + 0.025, f"{value:.3f}", ha="center", fontsize=9)

    axes[1, 0].plot(
        scaling.lengths,
        scaling.recurrent_ms,
        "o-",
        label="recurrent Python",
        color="#d1495b",
    )
    axes[1, 0].plot(
        scaling.lengths,
        scaling.quadratic_ms,
        "s-",
        label="full matrix",
        color="#6d597a",
    )
    axes[1, 0].plot(
        scaling.lengths,
        scaling.chunked_ms,
        "^-",
        label="chunked educational",
        color="#2a9d8f",
    )
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel("sequence length")
    axes[1, 0].set_ylabel("measured CPU wall time (ms, median)")
    axes[1, 0].set_title("C  Measured scaling (not a fused-kernel benchmark)")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].plot(
        scaling.lengths,
        scaling.quadratic_matrix_mb,
        "s-",
        label="full L x L decay matrix",
        color="#6d597a",
    )
    axes[1, 1].plot(
        scaling.lengths,
        scaling.chunk_local_matrix_mb,
        "^-",
        label="chunk-local decay blocks",
        color="#e76f51",
    )
    axes[1, 1].set_xscale("log", base=2)
    axes[1, 1].set_yscale("log", base=2)
    axes[1, 1].set_xlabel("sequence length")
    axes[1, 1].set_ylabel("materialized decay storage (MiB)")
    axes[1, 1].set_title("D  The quadratic working set is the real problem")
    axes[1, 1].legend(frameon=False)

    figure.suptitle(
        "Mamba-2 / SSD: exact duality, causal memory, and honest compute tradeoffs",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At fixed heads and Q=32, predict full and chunk-local decay storage when L doubles. Forecast whether unfused chunked Python must be faster.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass
class ScalingResult:
    lengths: list[int]
    recurrent_ms: list[float]
    quadratic_ms: list[float]
    chunked_ms: list[float]
    quadratic_matrix_mb: list[float]
    chunk_local_matrix_mb: list[float]

def _median_runtime_ms(
    function: Any,
    repeats: int,
    device: t.device | str,
) -> float:
    function()
    if t.device(device).type == "cuda":
        t.cuda.synchronize(t.device(device))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        if t.device(device).type == "cuda":
            t.cuda.synchronize(t.device(device))
        samples.append((time.perf_counter() - start) * 1000)
    return float(t.tensor(samples).median())

# EXERCISE
def measure_ssd_scaling(
    lengths: Iterable[int] = (32, 64, 128, 256),
    *,
    chunk_size: int = 16,
    repeats: int = 3,
    device: t.device | str = "cpu",
) -> ScalingResult:
    """Measure wall time and exact sizes of the dominant decay matrices."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def measure_ssd_scaling(
    lengths: Iterable[int] = (32, 64, 128, 256),
    *,
    chunk_size: int = 16,
    repeats: int = 3,
    device: t.device | str = "cpu",
) -> ScalingResult:
    """Measure wall time and exact sizes of the dominant decay matrices."""

    lengths = list(lengths)
    recurrent_ms, quadratic_ms, chunked_ms = [], [], []
    quadratic_mb, chunk_mb = [], []
    for length in lengths:
        X, A, B, C = make_ssd_inputs(
            length=length,
            batch=1,
            n_heads=2,
            n_groups=1,
            head_dim=4,
            d_state=4,
            dtype=t.float32,
            device=device,
        )
        with t.inference_mode():
            recurrent_ms.append(
                _median_runtime_ms(
                    lambda: ssd_recurrent(X, A, B, C), repeats, device
                )
            )
            quadratic_ms.append(
                _median_runtime_ms(
                    lambda: ssd_quadratic(X, A, B, C), repeats, device
                )
            )
            chunked_ms.append(
                _median_runtime_ms(
                    lambda: ssd_chunked(X, A, B, C, chunk_size),
                    repeats,
                    device,
                )
            )
        bytes_per = X.element_size()
        quadratic_mb.append(1 * 2 * length * length * bytes_per / 2**20)
        padded = math.ceil(length / chunk_size) * chunk_size
        chunk_mb.append(1 * 2 * padded * chunk_size * bytes_per / 2**20)
    return ScalingResult(
        lengths,
        recurrent_ms,
        quadratic_ms,
        chunked_ms,
        quadratic_mb,
        chunk_mb,
    )
# END SOLUTION

# EXERCISE
def exact_parity_metrics(
    *,
    length: int = 48,
    chunk_size: int = 8,
    device: t.device | str = "cpu",
) -> dict[str, float]:
    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def exact_parity_metrics(
    *,
    length: int = 48,
    chunk_size: int = 8,
    device: t.device | str = "cpu",
) -> dict[str, float]:
    X, A, B, C = make_ssd_inputs(length=length, device=device)
    recurrent, recurrent_state = ssd_recurrent(X, A, B, C)
    quadratic = ssd_quadratic(X, A, B, C)
    chunked, chunked_state = ssd_chunked(X, A, B, C, chunk_size)
    return {
        "recurrent_quadratic_max_abs_diff": float((recurrent - quadratic).abs().max()),
        "recurrent_chunked_max_abs_diff": float((recurrent - chunked).abs().max()),
        "final_state_max_abs_diff": float((recurrent_state - chunked_state).abs().max()),
    }
# END SOLUTION


def make_signature_figure(
    parity: dict[str, float],
    official_parity: dict[str, float],
    recall: RecallExperiment,
    scaling: ScalingResult,
    output_path: str | Path,
) -> Path:
    """Render the learner-facing evidence, controls, and scaling in one figure."""

    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    figure.patch.set_facecolor("#f7f7f5")
    for axis in axes.flat:
        axis.set_facecolor("#ffffff")
        axis.grid(axis="y", color="#d9d9d4", linewidth=0.8, alpha=0.65)

    errors = [
        parity["recurrent_quadratic_max_abs_diff"],
        parity["recurrent_chunked_max_abs_diff"],
        official_parity["output_max_abs_diff"],
    ]
    labels = ["recurrent vs\nquadratic", "recurrent vs\nchunked", "chunked vs\nofficial"]
    axes[0, 0].bar(labels, errors, color=["#2a6f97", "#2a9d8f", "#6d597a"])
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("max absolute error (float64)")
    axes[0, 0].set_title("A  One operator, three factorizations")
    axes[0, 0].set_ylim(min(errors) * 0.7, max(errors) * 2.2)
    for index, value in enumerate(errors):
        axes[0, 0].annotate(
            f"{value:.1e}",
            (index, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    accuracy_labels = ["Mamba-2\nSSD", "state\nablated", "local\nconv", "shuffled\nlabels", "2x length\nOOD"]
    accuracies = [
        recall.mamba_accuracy,
        recall.state_ablated_accuracy,
        recall.local_conv_accuracy,
        recall.shuffled_label_accuracy,
        recall.ood_length_accuracy,
    ]
    axes[0, 1].bar(
        accuracy_labels,
        accuracies,
        color=["#2a9d8f", "#d1495b", "#e9c46a", "#8d99ae", "#2a6f97"],
    )
    axes[0, 1].axhline(0.5, color="#333333", linestyle="--", linewidth=1, label="chance")
    axes[0, 1].set_ylim(0, 1.08)
    axes[0, 1].set_ylabel("held-out accuracy")
    axes[0, 1].set_title("B  Recurrent state carries the delayed bit")
    axes[0, 1].legend(frameon=False, loc="upper right")
    for index, value in enumerate(accuracies):
        axes[0, 1].text(index, value + 0.025, f"{value:.3f}", ha="center", fontsize=9)

    axes[1, 0].plot(
        scaling.lengths,
        scaling.recurrent_ms,
        "o-",
        label="recurrent Python",
        color="#d1495b",
    )
    axes[1, 0].plot(
        scaling.lengths,
        scaling.quadratic_ms,
        "s-",
        label="full matrix",
        color="#6d597a",
    )
    axes[1, 0].plot(
        scaling.lengths,
        scaling.chunked_ms,
        "^-",
        label="chunked educational",
        color="#2a9d8f",
    )
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel("sequence length")
    axes[1, 0].set_ylabel("measured CPU wall time (ms, median)")
    axes[1, 0].set_title("C  Measured scaling (not a fused-kernel benchmark)")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].plot(
        scaling.lengths,
        scaling.quadratic_matrix_mb,
        "s-",
        label="full L x L decay matrix",
        color="#6d597a",
    )
    axes[1, 1].plot(
        scaling.lengths,
        scaling.chunk_local_matrix_mb,
        "^-",
        label="chunk-local decay blocks",
        color="#e76f51",
    )
    axes[1, 1].set_xscale("log", base=2)
    axes[1, 1].set_yscale("log", base=2)
    axes[1, 1].set_xlabel("sequence length")
    axes[1, 1].set_ylabel("materialized decay storage (MiB)")
    axes[1, 1].set_title("D  The quadratic working set is the real problem")
    axes[1, 1].legend(frameon=False)

    figure.suptitle(
        "Mamba-2 / SSD: exact duality, causal memory, and honest compute tradeoffs",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_scaling_storage_without_benchmark(measure_ssd_scaling, ScalingResult)
    tests.test_exact_metrics_on_hand_oracle(exact_parity_metrics)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature Result
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast the four panels before inspecting the saved reference: operator errors, main/control accuracies, CPU timing and materialized decay storage. Distinguish the 1,024-example
monitored evaluation from untouched TEST.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    parity = exact_parity_metrics(length=48, chunk_size=8)
if MAIN:
    official_parity = official_ssd_reference_parity(length=32, chunk_size=8)
if MAIN:
    recall_result = run_delayed_recall_experiment(steps=100)
if MAIN:
    tests.test_delayed_recall_scientific_controls(recall_result)
if MAIN:
    scaling_result = measure_ssd_scaling((64, 128, 256, 512, 1024), chunk_size=32, repeats=3)

if MAIN:
    signature_path = root_dir / "chapter5_modern_architectures/exercises/part4_mamba2_ssd/media/mamba2_ssd_signature.png"
if MAIN:
    make_signature_figure(parity, official_parity, recall_result, scaling_result, signature_path)
if MAIN:
    display(Image(filename=str(signature_path)))

if MAIN:
    print("Numerical parity:", parity)
if MAIN:
    print("Official Listing 1 parity:", official_parity)
if MAIN:
    print("Held-out accuracies:")
if MAIN:
    print(f"  Mamba-2 SSD       {recall_result.mamba_accuracy:.3f}")
if MAIN:
    print(f"  state ablated     {recall_result.state_ablated_accuracy:.3f}")
if MAIN:
    print(f"  local convolution {recall_result.local_conv_accuracy:.3f}")
if MAIN:
    print(f"  shuffled labels   {recall_result.shuffled_label_accuracy:.3f}")
if MAIN:
    print(f"  doubled length    {recall_result.ood_length_accuracy:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/mamba2_ssd_signature.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Read the timing panel literally.** In this saved panel, recurrent Python is slower than chunked code at every plotted length; the full-matrix path is faster at the
shortest lengths. Neither ordering
measures the official fused CUDA speedup. The weak doubled-length recall (0.753 versus 1.000 at training length) remains an important limitation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Interpretation - what the signature result says</summary>

The recurrence, full matrix, chunked factorization, and official Listing 1 implementation agree to float64 rounding error. The learned model is not merely using its local
convolution: removing recurrent carry collapses held-out accuracy to chance, as do the finite-convolution and shuffled-label controls. Doubled-length accuracy is a stress test and
may be lower than in-distribution accuracy; report it as extrapolation evidence, not a theorem.

The CPU timing panel often makes the unfused chunked code look slower than the Python recurrence at these small sizes. That is a useful negative result. SSD's systems claim
concerns large, fused, hardware-aware kernels; the memory panel is the portable structural result you can already verify here.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself

Change `chunk_size` below. Exact outputs should not change, but intermediate memory and CPU timing will. Then change `d_state` in `make_ssd_inputs`: parity should survive while the
recurrent cache grows linearly in state dimension.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Choose a chunk size and state width. Predict output parity and how the cache dimensions and chunk-local storage change.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    X_play, A_play, B_play, C_play = make_ssd_inputs(length=72, d_state=7, seed=21)
if MAIN:
    oracle_play, _ = ssd_recurrent(X_play, A_play, B_play, C_play)
if MAIN:
    for chunk_size in (4, 8, 16, 24):
        candidate, _ = ssd_chunked(X_play, A_play, B_play, C_play, chunk_size)
        print(f"chunk={chunk_size:2d} max error={(candidate-oracle_play).abs().max().item():.2e}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself — exact three-token memory

Use the methods you implemented to change `PLAY_DECAY`, `PLAY_CARRY` and `PLAY_CHUNK_SIZE`. This is a tiny CPU-only analytic probe; it trains no model and reads no checkpoint.

At decay 0.5 and carry 1, forecast the full mixing matrix, outputs and final state for X=[2,3,5]. Compare carry-zero ablation. Explain why changing only chunk size should not
change either the outputs or final cache. Then predict decay 0.25 or carry 0.5 before running.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PLAY_DECAY = 0.5
    PLAY_CARRY = 1.0
    PLAY_CHUNK_SIZE = 2
    play_x = t.tensor([2., 3., 5.], dtype=t.float64).reshape(1, 3, 1, 1)
    play_a = t.full((1, 3, 1), math.log(PLAY_DECAY), dtype=t.float64)
    play_bc = t.ones((1, 3, 1, 1), dtype=t.float64)
    play_y, play_state = ssd_recurrent(play_x, play_a, play_bc, play_bc, carry_scale=PLAY_CARRY)
    play_full = ssd_quadratic(play_x, play_a, play_bc, play_bc)
    play_chunk, play_boundary = ssd_chunked(play_x, play_a, play_bc, play_bc, PLAY_CHUNK_SIZE)
    play_ablated, _ = ssd_recurrent(play_x, play_a, play_bc, play_bc, carry_scale=0.)
    # The same-operator comparison uses unmodified carry in every schedule.
    play_reference, _ = ssd_recurrent(play_x, play_a, play_bc, play_bc)
    t.testing.assert_close(play_full, play_reference, atol=1e-12, rtol=0.)
    t.testing.assert_close(play_chunk, play_reference, atol=1e-12, rtol=0.)
    print("chosen carry outputs:", play_y.flatten().tolist(), "final state:", play_state.item())
    print("unmodified operator:", play_reference.flatten().tolist(), "ablated:", play_ablated.flatten().tolist())
    print("chunked final state:", play_boundary.item())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    image = axes[0].imshow(semiseparable_matrix(play_a, play_bc, play_bc)[0, 0].numpy(), vmin=0., vmax=1.)
    axes[0].set(xlabel="source token", ylabel="destination token", title="SSD mixing matrix (unmodified carry)", xticks=range(3), yticks=range(3))
    fig.colorbar(image, ax=axes[0], label="mixing weight")
    axes[1].plot(range(3), play_y.flatten().numpy(), "o-", label="chosen carry")
    axes[1].plot(range(3), play_reference.flatten().numpy(), "x--", label="unmodified recurrence")
    axes[1].plot(range(3), play_ablated.flatten().numpy(), "s:", label="carry ablated")
    axes[1].set(xlabel="token position", ylabel="output", title="Current writes versus retained memory", xticks=range(3))
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/mamba2_cpu_memory_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Released-model connection
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Paper and official checkpoint connection

Read [Transformers are SSMs](https://arxiv.org/abs/2405.21060), especially the semiseparable matrix and SSD algorithm, alongside the official repository's [`ssd_minimal.py`](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py) and [`mamba2_simple.py`](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py).

We use the released [`state-spaces/mamba2-130m`](https://huggingface.co/state-spaces/mamba2-130m), pinned to commit `3a5aea0c`. You'll map its 219 tensors onto your own blocks, run it on CPU, and compare its logits with the reference implementation's.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def official_checkpoint_manifest() -> dict[str, Any]:
    """Read the pinned official Mamba-2 config without downloading its weights."""

    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(
        REAL_MAMBA2_MODEL_ID,
        "config.json",
        revision=REAL_MAMBA2_REVISION,
    )
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return {
        "model_id": REAL_MAMBA2_MODEL_ID,
        "revision": REAL_MAMBA2_REVISION,
        "d_model": config["d_model"],
        "n_layer": config["n_layer"],
        "vocab_size": config["vocab_size"],
        "ssm_layer": config["ssm_cfg"]["layer"],
    }

if MAIN:
    print(official_checkpoint_manifest())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 12 - gradients and a stacked LM

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-30 minutes on this exercise.
> ```
> **Purpose:** Finish the architecture rather than stopping at one block. Differentiate all three SSD schedules and stack cached blocks into a token LM.

<details><summary>Expected output</summary>

```text
recurrent/quadratic gradient error < 1e-11
recurrent/chunked gradient error   < 1e-11
stacked LM full/cache logits error < 2e-6
```

</details>

<details><summary>Help - common bug</summary>

The stacked cache is a list with one convolution state and one SSD state per layer. A single shared cache silently mixes different residual-stream representations.

</details>

<details><summary>Interpretation</summary>

Gradient parity establishes that training sees the same operator, not merely similar forward values.

</details>

<details><summary>Worked formulation</summary>

```python
def exact_gradient_parity_metrics(seed: int = 17, device: str | t.device = "cpu") -> dict[str, float]:
    """Compare gradients from the recurrent, quadratic, and chunked schedules."""

    base = make_ssd_inputs(length=12, seed=seed, device=device)
    variants = [tuple(value.clone().requires_grad_() for value in base) for _ in range(3)]
    recurrent = ssd_recurrent(*variants[0])[0]
    quadratic = ssd_quadratic(*variants[1])
    chunked = ssd_chunked(*variants[2], chunk_size=4)[0]
    gradients = [
        t.autograd.grad(output.square().mean(), inputs)
        for output, inputs in zip((recurrent, quadratic, chunked), variants, strict=True)
    ]

    def difference(left: tuple[t.Tensor, ...], right: tuple[t.Tensor, ...]) -> float:
        return max(float((a - b).abs().max().detach()) for a, b in zip(left, right, strict=True))

    return {
        "recurrent_quadratic_gradient_max_abs_diff": difference(gradients[0], gradients[1]),
        "recurrent_chunked_gradient_max_abs_diff": difference(gradients[0], gradients[2]),
    }


class TinyStackedMamba2LM(nn.Module):
    """A small token LM built from the same learner-authored cached blocks."""

    def __init__(self, vocab_size: int = 47, n_layers: int = 2, config: Mamba2Config | None = None):
        super().__init__()
        self.config = config or Mamba2Config()
        self.embedding = nn.Embedding(vocab_size, self.config.d_model)
        self.layers = nn.ModuleList(
            [Mamba2BlockFromScratch(self.config) for _ in range(n_layers)]
        )
        self.final_norm = nn.RMSNorm(self.config.d_model)
        self.lm_head = nn.Linear(self.config.d_model, vocab_size, bias=False)

    def forward(self, input_ids: t.Tensor) -> t.Tensor:
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.lm_head(self.final_norm(hidden))

    def forward_recurrent(self, input_ids: t.Tensor) -> tuple[t.Tensor, list[Mamba2Cache]]:
        batch = input_ids.shape[0]
        caches = [
            layer.allocate_cache(
                batch,
                device=input_ids.device,
                dtype=self.embedding.weight.dtype,
            )
            for layer in self.layers
        ]
        logits = []
        for position in range(input_ids.shape[1]):
            hidden = self.embedding(input_ids[:, position])
            next_caches = []
            for layer, cache in zip(self.layers, caches, strict=True):
                hidden, cache = layer.step(hidden, cache)
                next_caches.append(cache)
            caches = next_caches
            logits.append(self.lm_head(self.final_norm(hidden)))
        return t.cat(logits, dim=1), caches


tests.test_recurrent_quadratic_chunked_gradient_parity(exact_gradient_parity_metrics)
tests.test_tiny_stacked_lm_full_vs_recurrent_cache(TinyStackedMamba2LM)
```

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast forward/gradient parity and stacked full/cache parity.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def exact_gradient_parity_metrics(seed: int = 17, device: str | t.device = "cpu") -> dict[str, float]:
    """Compare gradients from the recurrent, quadratic, and chunked schedules."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def exact_gradient_parity_metrics(seed: int = 17, device: str | t.device = "cpu") -> dict[str, float]:
    """Compare gradients from the recurrent, quadratic, and chunked schedules."""

    base = make_ssd_inputs(length=12, seed=seed, device=device)
    variants = [tuple(value.clone().requires_grad_() for value in base) for _ in range(3)]
    recurrent = ssd_recurrent(*variants[0])[0]
    quadratic = ssd_quadratic(*variants[1])
    chunked = ssd_chunked(*variants[2], chunk_size=4)[0]
    gradients = [
        t.autograd.grad(output.square().mean(), inputs)
        for output, inputs in zip((recurrent, quadratic, chunked), variants, strict=True)
    ]

    def difference(left: tuple[t.Tensor, ...], right: tuple[t.Tensor, ...]) -> float:
        return max(float((a - b).abs().max().detach()) for a, b in zip(left, right, strict=True))

    return {
        "recurrent_quadratic_gradient_max_abs_diff": difference(gradients[0], gradients[1]),
        "recurrent_chunked_gradient_max_abs_diff": difference(gradients[0], gradients[2]),
    }
# END SOLUTION


# EXERCISE
class TinyStackedMamba2LM(nn.Module):
    """A small token LM built from the same learner-authored cached blocks."""

    def __init__(self, vocab_size: int = 47, n_layers: int = 2, config: Mamba2Config | None = None):
        raise NotImplementedError()

    def forward(self, input_ids: t.Tensor) -> t.Tensor:
        raise NotImplementedError()

    def forward_recurrent(self, input_ids: t.Tensor) -> tuple[t.Tensor, list[Mamba2Cache]]:
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class TinyStackedMamba2LM(nn.Module):
    """A small token LM built from the same learner-authored cached blocks."""

    def __init__(self, vocab_size: int = 47, n_layers: int = 2, config: Mamba2Config | None = None):
        super().__init__()
        self.config = config or Mamba2Config()
        self.embedding = nn.Embedding(vocab_size, self.config.d_model)
        self.layers = nn.ModuleList(
            [Mamba2BlockFromScratch(self.config) for _ in range(n_layers)]
        )
        self.final_norm = nn.RMSNorm(self.config.d_model)
        self.lm_head = nn.Linear(self.config.d_model, vocab_size, bias=False)

    def forward(self, input_ids: t.Tensor) -> t.Tensor:
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.lm_head(self.final_norm(hidden))

    def forward_recurrent(self, input_ids: t.Tensor) -> tuple[t.Tensor, list[Mamba2Cache]]:
        batch = input_ids.shape[0]
        caches = [
            layer.allocate_cache(
                batch,
                device=input_ids.device,
                dtype=self.embedding.weight.dtype,
            )
            for layer in self.layers
        ]
        logits = []
        for position in range(input_ids.shape[1]):
            hidden = self.embedding(input_ids[:, position])
            next_caches = []
            for layer, cache in zip(self.layers, caches, strict=True):
                hidden, cache = layer.step(hidden, cache)
                next_caches.append(cache)
            caches = next_caches
            logits.append(self.lm_head(self.final_norm(hidden)))
        return t.cat(logits, dim=1), caches
# END SOLUTION

if MAIN:
    tests.test_recurrent_quadratic_chunked_gradient_parity(exact_gradient_parity_metrics)
if MAIN:
    tests.test_tiny_stacked_lm_full_vs_recurrent_cache(TinyStackedMamba2LM)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    gradient_metrics = exact_gradient_parity_metrics()
if MAIN:
    print("gradient parity:", gradient_metrics)
if MAIN:
    assert max(gradient_metrics.values()) < 1e-11

if MAIN:
    t.manual_seed(19)
if MAIN:
    tiny_lm = TinyStackedMamba2LM(vocab_size=47, n_layers=2).eval()
if MAIN:
    tiny_ids = t.randint(0, 47, (2, 16))
if MAIN:
    with t.inference_mode():
        full_logits = tiny_lm(tiny_ids)
        cache_logits, layer_caches = tiny_lm.forward_recurrent(tiny_ids)
if MAIN:
    cache_error = float((full_logits - cache_logits).abs().max())
if MAIN:
    print("stacked LM logits:", tuple(full_logits.shape), "| cache error:", cache_error)
if MAIN:
    assert cache_error < 2e-6 and len(layer_caches) == 2

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 13 - map the released Mamba-2 130M model

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-45 minutes on this exercise.
> ```
> **Purpose:** Convert the actual pinned release into the learner architecture and compare every layer against an independent Transformers Mamba-2 implementation on two real
> tokenized prompts.

The native release and Transformers schemas differ in one name only: `backbone.embedding.weight` versus `backbone.embeddings.weight`. We promote the released fp16 tensors to
float32 for this CPU comparison so 24 layers of fp16 rounding do not obscure implementation parity.
Transformers' 25 `hidden_states` are the embedding output, the outputs of layers 0 to 22, and the final norm's output (in place of layer 23's), so line your states up the same way.

<details><summary>Expected output</summary>

```text
mapped tensors:       219
hidden states:        25
hidden max |diff|:    < 0.002
logits max |diff|:    < 0.0005
top-1 agreement:      1.0
top token IDs:        (320, 253) in both models
```

</details>

<details><summary>Help - common bug</summary>

The tokenizer vocabulary is 50277, but the released embedding and unembedding matrices are padded to 50288. The official mixer gates **before** RMS normalization; the earlier
compact teaching block uses a simpler arrangement and cannot accept these weights unchanged.

</details>

<details><summary>Interpretation</summary>

Strict loading proves architectural coverage: no tensor is ignored. Hidden-state parity localizes agreement throughout the 24-layer computation, while final-logit and top-token
parity rule out a merely shape-correct model.

</details>

<details><summary>Worked formulation</summary>

```python
import gc

REAL_MAMBA2_PROMPT_TOKEN_IDS = ((46, 31834, 3210, 476), (510, 5798, 2206, 327))

@dataclass(frozen=True)
class ReleasedMamba2Config:
    vocab_size: int = 50288
    d_model: int = 768
    n_layers: int = 24
    d_inner: int = 1536
    n_heads: int = 24
    head_dim: int = 64
    d_state: int = 128
    n_groups: int = 1
    d_conv: int = 4
    chunk_size: int = 8
    eps: float = 1e-5

    @property
    def conv_dim(self) -> int:
        return self.d_inner + 2 * self.n_groups * self.d_state

    @property
    def projection_size(self) -> int:
        return 2 * self.d_inner + 2 * self.n_groups * self.d_state + self.n_heads


class ReleasedRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(width))
        self.eps = eps

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        dtype = inputs.dtype
        values = inputs.float()
        values = values * t.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * values.to(dtype)


class ReleasedGatedRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(width))
        self.eps = eps

    def forward(self, inputs: t.Tensor, gate: t.Tensor) -> t.Tensor:
        dtype = inputs.dtype
        values = inputs.float() * F.silu(gate.float())
        values = values * t.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * values.to(dtype)


class ReleasedMamba2MixerFromScratch(nn.Module):
    """Faithful unfused Mamba-2 mixer matching the released 130M tensor schema."""

    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.d_model, config.projection_size, bias=False)
        self.conv1d = nn.Conv1d(
            config.conv_dim,
            config.conv_dim,
            config.d_conv,
            groups=config.conv_dim,
            bias=True,
        )
        self.dt_bias = nn.Parameter(t.empty(config.n_heads))
        self.A_log = nn.Parameter(t.empty(config.n_heads))
        self.D = nn.Parameter(t.ones(config.n_heads))
        self.norm = ReleasedGatedRMSNorm(config.d_inner, config.eps)
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)

    def forward(self, hidden: t.Tensor) -> t.Tensor:
        dtype = hidden.dtype
        gate, XBC, raw_dt = self.in_proj(hidden).split(
            [self.config.d_inner, self.config.conv_dim, self.config.n_heads], dim=-1
        )
        XBC = F.silu(causal_depthwise_conv1d(XBC, self.conv1d.weight[:, 0], self.conv1d.bias))
        X, B, C = XBC.split(
            [
                self.config.d_inner,
                self.config.n_groups * self.config.d_state,
                self.config.n_groups * self.config.d_state,
            ],
            dim=-1,
        )
        batch, length, _ = X.shape
        X = X.reshape(batch, length, self.config.n_heads, self.config.head_dim).float()
        B = B.reshape(batch, length, self.config.n_groups, self.config.d_state).float()
        C = C.reshape(batch, length, self.config.n_groups, self.config.d_state).float()
        dt = F.softplus(raw_dt + self.dt_bias).float()
        continuous_A = -self.A_log.float().exp()
        Y, _ = ssd_chunked(
            X * dt[..., None],
            continuous_A[None, None] * dt,
            B,
            C,
            self.config.chunk_size,
        )
        Y = Y + self.D.float()[None, None, :, None] * X
        Y = self.norm(Y.reshape(batch, length, self.config.d_inner), gate)
        return self.out_proj(Y.to(dtype))


class ReleasedMamba2BlockFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.norm = ReleasedRMSNorm(config.d_model, config.eps)
        self.mixer = ReleasedMamba2MixerFromScratch(config)

    def forward(self, hidden: t.Tensor) -> t.Tensor:
        residual = hidden.float()
        normalized = self.norm(hidden.to(self.norm.weight.dtype))
        return residual + self.mixer(normalized)


class ReleasedMamba2BackboneFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [ReleasedMamba2BlockFromScratch(config) for _ in range(config.n_layers)]
        )
        self.norm_f = ReleasedRMSNorm(config.d_model, config.eps)

    def forward(self, input_ids: t.Tensor) -> tuple[t.Tensor, tuple[t.Tensor, ...]]:
        hidden = self.embeddings(input_ids)
        hidden_states = []
        for layer in self.layers:
            hidden = layer(hidden)
            hidden_states.append(hidden)
        hidden = self.norm_f(hidden)
        hidden_states.append(hidden)
        return hidden, tuple(hidden_states)


class ReleasedMamba2LMFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.backbone = ReleasedMamba2BackboneFromScratch(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids: t.Tensor) -> tuple[t.Tensor, tuple[t.Tensor, ...]]:
        hidden, hidden_states = self.backbone(input_ids)
        logits = self.lm_head(hidden.to(self.lm_head.weight.dtype)).float()
        return logits, hidden_states


@dataclass(frozen=True)
class ReleasedCheckpointParity:
    mapped_tensor_count: int
    hidden_state_count: int
    hidden_max_abs_diff: float
    hidden_mean_abs_diff: float
    logits_max_abs_diff: float
    logits_mean_abs_diff: float
    top1_agreement: float
    reference_top_tokens: tuple[int, ...]
    learner_top_tokens: tuple[int, ...]


def native_to_released_state_dict(native: dict[str, t.Tensor]) -> dict[str, t.Tensor]:
    """Convert the release's single native-vs-HF embedding name difference."""

    mapped = {
        ("backbone.embeddings.weight" if key == "backbone.embedding.weight" else key): value.float()
        for key, value in native.items()
    }
    if len(mapped) != 219:
        raise AssertionError(f"expected 219 released tensors, found {len(mapped)}")
    return mapped


def _load_released_state_dict() -> dict[str, t.Tensor]:
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        REAL_MAMBA2_MODEL_ID,
        revision=REAL_MAMBA2_REVISION,
        allow_patterns=["config.json", "pytorch_model.bin"],
    )
    native = t.load(
        Path(snapshot) / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    return native_to_released_state_dict(native)


def _released_hf_config():
    from transformers import Mamba2Config as HFMamba2Config

    from hf_mamba_cpu import route_cpu_mamba_ops_to_torch

    # Transformers sends Mamba2's ops to the CUDA-only causal-conv1d and mamba-ssm kernels
    # whenever they are installed. Route CPU tensors to its own PyTorch implementation.
    route_cpu_mamba_ops_to_torch()
    return HFMamba2Config(
        vocab_size=50288,
        hidden_size=768,
        num_hidden_layers=24,
        expand=2,
        num_heads=24,
        head_dim=64,
        state_size=128,
        n_groups=1,
        conv_kernel=4,
        chunk_size=8,
        tie_word_embeddings=True,
        residual_in_fp32=True,
        use_bias=False,
        use_conv_bias=True,
    )


def verify_released_mamba2_parity(device: str | t.device = "cpu") -> ReleasedCheckpointParity:
    """Strictly map the 130M release and compare two independent implementations."""

    from transformers import Mamba2ForCausalLM

    state = _load_released_state_dict()
    with t.device("meta"):
        learner = ReleasedMamba2LMFromScratch(ReleasedMamba2Config())
        reference = Mamba2ForCausalLM(_released_hf_config())
    learner.load_state_dict(state, strict=True, assign=True)
    reference.load_state_dict(state, strict=True, assign=True)
    learner = learner.to(device).eval()
    reference = reference.to(device).eval()
    input_ids = t.tensor(REAL_MAMBA2_PROMPT_TOKEN_IDS, dtype=t.long, device=device)
    with t.inference_mode():
        learner_logits, learner_hidden = learner(input_ids)
        learner_embedding = learner.backbone.embeddings(input_ids)
        reference_output = reference(
            input_ids,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    # Transformers lists the embedding output first, then each layer's output, with the final norm's output in place of
    # the last layer's: line ours up the same way.
    learner_states = (learner_embedding, *learner_hidden[:-2], learner_hidden[-1])
    hidden_differences = [
        (left.float() - right.float()).abs()
        for left, right in zip(learner_states, reference_output.hidden_states, strict=True)
    ]
    logits_difference = (learner_logits - reference_output.logits).abs()
    learner_top = learner_logits[:, -1].argmax(-1)
    reference_top = reference_output.logits[:, -1].argmax(-1)
    result = ReleasedCheckpointParity(
        mapped_tensor_count=len(state),
        hidden_state_count=len(hidden_differences),
        hidden_max_abs_diff=max(float(value.max()) for value in hidden_differences),
        hidden_mean_abs_diff=max(float(value.mean()) for value in hidden_differences),
        logits_max_abs_diff=float(logits_difference.max()),
        logits_mean_abs_diff=float(logits_difference.mean()),
        top1_agreement=float((learner_top == reference_top).float().mean()),
        reference_top_tokens=tuple(reference_top.cpu().tolist()),
        learner_top_tokens=tuple(learner_top.cpu().tolist()),
    )
    del learner, reference, state
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()
    return result
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import gc

REAL_MAMBA2_PROMPT_TOKEN_IDS = ((46, 31834, 3210, 476), (510, 5798, 2206, 327))

@dataclass(frozen=True)
class ReleasedMamba2Config:
    vocab_size: int = 50288
    d_model: int = 768
    n_layers: int = 24
    d_inner: int = 1536
    n_heads: int = 24
    head_dim: int = 64
    d_state: int = 128
    n_groups: int = 1
    d_conv: int = 4
    chunk_size: int = 8
    eps: float = 1e-5

    @property
    def conv_dim(self) -> int:
        return self.d_inner + 2 * self.n_groups * self.d_state

    @property
    def projection_size(self) -> int:
        return 2 * self.d_inner + 2 * self.n_groups * self.d_state + self.n_heads


class ReleasedRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(width))
        self.eps = eps

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        dtype = inputs.dtype
        values = inputs.float()
        values = values * t.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * values.to(dtype)


class ReleasedGatedRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(width))
        self.eps = eps

    def forward(self, inputs: t.Tensor, gate: t.Tensor) -> t.Tensor:
        dtype = inputs.dtype
        values = inputs.float() * F.silu(gate.float())
        values = values * t.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * values.to(dtype)


# EXERCISE
class ReleasedMamba2MixerFromScratch(nn.Module):
    """Faithful unfused Mamba-2 mixer matching the released 130M tensor schema."""

    def __init__(self, config: ReleasedMamba2Config):
        raise NotImplementedError()

    def forward(self, hidden: t.Tensor) -> t.Tensor:
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class ReleasedMamba2MixerFromScratch(nn.Module):
    """Faithful unfused Mamba-2 mixer matching the released 130M tensor schema."""

    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.d_model, config.projection_size, bias=False)
        self.conv1d = nn.Conv1d(
            config.conv_dim,
            config.conv_dim,
            config.d_conv,
            groups=config.conv_dim,
            bias=True,
        )
        self.dt_bias = nn.Parameter(t.empty(config.n_heads))
        self.A_log = nn.Parameter(t.empty(config.n_heads))
        self.D = nn.Parameter(t.ones(config.n_heads))
        self.norm = ReleasedGatedRMSNorm(config.d_inner, config.eps)
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)

    def forward(self, hidden: t.Tensor) -> t.Tensor:
        dtype = hidden.dtype
        gate, XBC, raw_dt = self.in_proj(hidden).split(
            [self.config.d_inner, self.config.conv_dim, self.config.n_heads], dim=-1
        )
        XBC = F.silu(causal_depthwise_conv1d(XBC, self.conv1d.weight[:, 0], self.conv1d.bias))
        X, B, C = XBC.split(
            [
                self.config.d_inner,
                self.config.n_groups * self.config.d_state,
                self.config.n_groups * self.config.d_state,
            ],
            dim=-1,
        )
        batch, length, _ = X.shape
        X = X.reshape(batch, length, self.config.n_heads, self.config.head_dim).float()
        B = B.reshape(batch, length, self.config.n_groups, self.config.d_state).float()
        C = C.reshape(batch, length, self.config.n_groups, self.config.d_state).float()
        dt = F.softplus(raw_dt + self.dt_bias).float()
        continuous_A = -self.A_log.float().exp()
        Y, _ = ssd_chunked(
            X * dt[..., None],
            continuous_A[None, None] * dt,
            B,
            C,
            self.config.chunk_size,
        )
        Y = Y + self.D.float()[None, None, :, None] * X
        Y = self.norm(Y.reshape(batch, length, self.config.d_inner), gate)
        return self.out_proj(Y.to(dtype))
# END SOLUTION


class ReleasedMamba2BlockFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.norm = ReleasedRMSNorm(config.d_model, config.eps)
        self.mixer = ReleasedMamba2MixerFromScratch(config)

    def forward(self, hidden: t.Tensor) -> t.Tensor:
        residual = hidden.float()
        normalized = self.norm(hidden.to(self.norm.weight.dtype))
        return residual + self.mixer(normalized)


class ReleasedMamba2BackboneFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [ReleasedMamba2BlockFromScratch(config) for _ in range(config.n_layers)]
        )
        self.norm_f = ReleasedRMSNorm(config.d_model, config.eps)

    def forward(self, input_ids: t.Tensor) -> tuple[t.Tensor, tuple[t.Tensor, ...]]:
        hidden = self.embeddings(input_ids)
        hidden_states = []
        for layer in self.layers:
            hidden = layer(hidden)
            hidden_states.append(hidden)
        hidden = self.norm_f(hidden)
        hidden_states.append(hidden)
        return hidden, tuple(hidden_states)


# EXERCISE
class ReleasedMamba2LMFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        raise NotImplementedError()

    def forward(self, input_ids: t.Tensor) -> tuple[t.Tensor, tuple[t.Tensor, ...]]:
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class ReleasedMamba2LMFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.backbone = ReleasedMamba2BackboneFromScratch(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids: t.Tensor) -> tuple[t.Tensor, tuple[t.Tensor, ...]]:
        hidden, hidden_states = self.backbone(input_ids)
        logits = self.lm_head(hidden.to(self.lm_head.weight.dtype)).float()
        return logits, hidden_states
# END SOLUTION


@dataclass(frozen=True)
class ReleasedCheckpointParity:
    mapped_tensor_count: int
    hidden_state_count: int
    hidden_max_abs_diff: float
    hidden_mean_abs_diff: float
    logits_max_abs_diff: float
    logits_mean_abs_diff: float
    top1_agreement: float
    reference_top_tokens: tuple[int, ...]
    learner_top_tokens: tuple[int, ...]


# EXERCISE
def native_to_released_state_dict(native: dict[str, t.Tensor]) -> dict[str, t.Tensor]:
    """Convert the release's single native-vs-HF embedding name difference."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def native_to_released_state_dict(native: dict[str, t.Tensor]) -> dict[str, t.Tensor]:
    """Convert the release's single native-vs-HF embedding name difference."""

    mapped = {
        ("backbone.embeddings.weight" if key == "backbone.embedding.weight" else key): value.float()
        for key, value in native.items()
    }
    if len(mapped) != 219:
        raise AssertionError(f"expected 219 released tensors, found {len(mapped)}")
    return mapped
# END SOLUTION


def _load_released_state_dict() -> dict[str, t.Tensor]:
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        REAL_MAMBA2_MODEL_ID,
        revision=REAL_MAMBA2_REVISION,
        allow_patterns=["config.json", "pytorch_model.bin"],
    )
    native = t.load(
        Path(snapshot) / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    return native_to_released_state_dict(native)


def _released_hf_config():
    from transformers import Mamba2Config as HFMamba2Config

    from hf_mamba_cpu import route_cpu_mamba_ops_to_torch

    # Transformers sends Mamba2's ops to the CUDA-only causal-conv1d and mamba-ssm kernels
    # whenever they are installed. Route CPU tensors to its own PyTorch implementation.
    route_cpu_mamba_ops_to_torch()
    return HFMamba2Config(
        vocab_size=50288,
        hidden_size=768,
        num_hidden_layers=24,
        expand=2,
        num_heads=24,
        head_dim=64,
        state_size=128,
        n_groups=1,
        conv_kernel=4,
        chunk_size=8,
        tie_word_embeddings=True,
        residual_in_fp32=True,
        use_bias=False,
        use_conv_bias=True,
    )


# EXERCISE
def verify_released_mamba2_parity(device: str | t.device = "cpu") -> ReleasedCheckpointParity:
    """Strictly map the 130M release and compare two independent implementations."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def verify_released_mamba2_parity(device: str | t.device = "cpu") -> ReleasedCheckpointParity:
    """Strictly map the 130M release and compare two independent implementations."""

    from transformers import Mamba2ForCausalLM

    state = _load_released_state_dict()
    with t.device("meta"):
        learner = ReleasedMamba2LMFromScratch(ReleasedMamba2Config())
        reference = Mamba2ForCausalLM(_released_hf_config())
    learner.load_state_dict(state, strict=True, assign=True)
    reference.load_state_dict(state, strict=True, assign=True)
    learner = learner.to(device).eval()
    reference = reference.to(device).eval()
    input_ids = t.tensor(REAL_MAMBA2_PROMPT_TOKEN_IDS, dtype=t.long, device=device)
    with t.inference_mode():
        learner_logits, learner_hidden = learner(input_ids)
        learner_embedding = learner.backbone.embeddings(input_ids)
        reference_output = reference(
            input_ids,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    # Transformers lists the embedding output first, then each layer's output, with the final norm's output in place of
    # the last layer's: line ours up the same way.
    learner_states = (learner_embedding, *learner_hidden[:-2], learner_hidden[-1])
    hidden_differences = [
        (left.float() - right.float()).abs()
        for left, right in zip(learner_states, reference_output.hidden_states, strict=True)
    ]
    logits_difference = (learner_logits - reference_output.logits).abs()
    learner_top = learner_logits[:, -1].argmax(-1)
    reference_top = reference_output.logits[:, -1].argmax(-1)
    result = ReleasedCheckpointParity(
        mapped_tensor_count=len(state),
        hidden_state_count=len(hidden_differences),
        hidden_max_abs_diff=max(float(value.max()) for value in hidden_differences),
        hidden_mean_abs_diff=max(float(value.mean()) for value in hidden_differences),
        logits_max_abs_diff=float(logits_difference.max()),
        logits_mean_abs_diff=float(logits_difference.mean()),
        top1_agreement=float((learner_top == reference_top).float().mean()),
        reference_top_tokens=tuple(reference_top.cpu().tolist()),
        learner_top_tokens=tuple(learner_top.cpu().tolist()),
    )
    del learner, reference, state
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()
    return result
# END SOLUTION

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_released_mapping_on_synthetic_tensors(native_to_released_state_dict)
    tests.test_released_gate_order(ReleasedGatedRMSNorm)
    tests.test_released_mixer_on_tiny_zero_projection(ReleasedMamba2MixerFromScratch, ReleasedMamba2Config)
    tests.test_released_mixer_literal_scalar_oracle(ReleasedMamba2MixerFromScratch, ReleasedMamba2Config)
    tests.test_released_lm_on_tiny_configuration(ReleasedMamba2LMFromScratch, ReleasedMamba2Config)
    tests.test_checkpoint_parity_assembly_without_weights(verify_released_mamba2_parity, ReleasedCheckpointParity)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before revealing the result, forecast mapped tensor count, hidden-state count, logit error and final top-token agreement for the exact pinned two-prompt comparison.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    released_parity = verify_released_mamba2_parity("cpu")
if MAIN:
    for name, value in released_parity.__dict__.items():
        print(f"{name:28s}", value)
if MAIN:
    assert released_parity.mapped_tensor_count == 219
if MAIN:
    assert released_parity.hidden_state_count == 25
if MAIN:
    assert released_parity.hidden_max_abs_diff < .002
if MAIN:
    assert released_parity.logits_max_abs_diff < 5e-4
if MAIN:
    assert released_parity.top1_agreement == 1.0
if MAIN:
    assert released_parity.reference_top_tokens == released_parity.learner_top_tokens

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 14 - the attention matrix of a real SSM layer

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

You built the semiseparable matrix from made-up decays and made-up `B` and `C`. Here you build it for a layer of the released model on a real sentence. `released_scan_inputs` (supplied) runs the
model up to a layer and returns that layer's convolved `X`, its step sizes `dt`, the per-step log-decays and `B`, `C`, exactly as the layer's own scan sees them.

Write `released_ssd_matrix(model, tokens, layer, head)`. It returns the `L x L` matrix `M` of one head such that `M @ X[0, :, head]` equals the layer's scan output for that head (before the `D` skip
connection). `semiseparable_matrix` gives the decay-and-`C B` part; the scan feeds `dt * X` in, so the column of source token `s` also carries a factor `dt_s`.

<details><summary>Hint</summary>

`semiseparable_matrix(log_decay, B, C)` has shape `[batch, heads, L, L]`. Take batch 0 and your head, then multiply every column `s` by `dt[0, s, head]`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def load_released_model(device: str | t.device = "cpu") -> "ReleasedMamba2LMFromScratch":
    """Build the 130M model from the pinned release (about 0.5 GB, downloaded once)."""

    from huggingface_hub import snapshot_download

    snapshot_download(
        REAL_MAMBA2_MODEL_ID,
        revision=REAL_MAMBA2_REVISION,
        allow_patterns=["config.json", "pytorch_model.bin"],
    )
    with t.device("meta"):
        model = ReleasedMamba2LMFromScratch(ReleasedMamba2Config())
    model.load_state_dict(_load_released_state_dict(), strict=True, assign=True)
    return model.to(device).eval()


@t.inference_mode()
def released_scan_inputs(
    model: "ReleasedMamba2LMFromScratch", tokens: t.Tensor, layer: int
) -> tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
    """Return (X [1,L,H,P], dt [1,L,H], log_decay [1,L,H], B [1,L,G,N], C [1,L,G,N]) as layer `layer` scans them."""

    hidden = model.backbone.embeddings(tokens)
    for block in model.backbone.layers[:layer]:
        hidden = block(hidden)
    block = model.backbone.layers[layer]
    mixer, config = block.mixer, block.mixer.config
    normalized = block.norm(hidden.to(block.norm.weight.dtype))
    _, XBC, raw_dt = mixer.in_proj(normalized).split([config.d_inner, config.conv_dim, config.n_heads], dim=-1)
    XBC = F.silu(causal_depthwise_conv1d(XBC, mixer.conv1d.weight[:, 0], mixer.conv1d.bias))
    X, B, C = XBC.split([config.d_inner, config.n_groups * config.d_state, config.n_groups * config.d_state], dim=-1)
    batch, length, _ = X.shape
    X = X.reshape(batch, length, config.n_heads, config.head_dim).float()
    B = B.reshape(batch, length, config.n_groups, config.d_state).float()
    C = C.reshape(batch, length, config.n_groups, config.d_state).float()
    dt = F.softplus(raw_dt + mixer.dt_bias).float()
    log_decay = -mixer.A_log.float().exp() * dt
    return X, dt, log_decay, B, C

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def released_ssd_matrix(
    model: "ReleasedMamba2LMFromScratch", tokens: t.Tensor, layer: int, head: int
) -> t.Tensor:
    """The L x L semiseparable matrix of one head of one layer, so that M @ x is that head's scan output."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def released_ssd_matrix(
    model: "ReleasedMamba2LMFromScratch", tokens: t.Tensor, layer: int, head: int
) -> t.Tensor:
    """The L x L semiseparable matrix of one head of one layer, so that M @ x is that head's scan output."""

    _, dt, log_decay, B, C = released_scan_inputs(model, tokens, layer)
    matrix = semiseparable_matrix(log_decay, B, C)[0, head]
    return matrix * dt[0, :, head][None, :]
# END SOLUTION

if MAIN:
    tests.test_released_ssd_matrix(released_ssd_matrix, ReleasedMamba2Config, ReleasedMamba2LMFromScratch)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Will the real layer's matrix look like local attention, like a uniform average, or like something else?

Pick a layer and a head of `mamba2-130m` and a 28-token sentence. A local-attention matrix would be a thin band along the diagonal; a uniform average would be a smooth lower triangle with
each row spread evenly over its past. Draw what you expect, then run the cell. It loads the 130M weights (about 0.5 GB, a few seconds on CPU once cached).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

REAL_PROMPT_TOKEN_IDS = (510, 5798, 2206, 327, 253, 1111, 15, 2635, 253, 4370, 13, 665, 574, 644, 17390, 407, 253, 3289, 13, 23686, 598, 285, 21939, 264, 387, 253, 5798, 15)
REAL_PROMPT_TOKEN_STRINGS = (
    "The", " cat", " sat", " on", " the", " mat", ".", " Then", " the", " dog", ",", " who", " had", " been",
    " asleep", " by", " the", " fire", ",", " woke", " up", " and", " bark", "ed", " at", " the", " cat", ".",
)


def plot_released_matrices(
    matrices: dict[tuple[int, int], t.Tensor], output_path: str | Path
) -> Path:
    """Heatmaps of |M| for chosen (layer, head) pairs, rows = destination token, columns = source token."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(matrices), figsize=(5.2 * len(matrices), 5.2), constrained_layout=True, squeeze=False)
    for axis, ((layer, head), matrix) in zip(axes[0], matrices.items()):
        image = axis.imshow(matrix.abs().numpy(), cmap="viridis", vmin=0.0)
        axis.set_title(f"layer {layer}, head {head}")
        axis.set_xlabel("source token")
        axis.set_ylabel("destination token")
        axis.set_xticks(range(len(matrix)), REAL_PROMPT_TOKEN_STRINGS[: len(matrix)], rotation=90, fontsize=6)
        axis.set_yticks(range(len(matrix)), REAL_PROMPT_TOKEN_STRINGS[: len(matrix)], fontsize=6)
        figure.colorbar(image, ax=axis, shrink=0.8, label="|M[t, s]|")
    figure.suptitle("The attention matrix of a real SSM layer: mamba2-130m on a 28-token sentence")
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    released_model = load_released_model()
    prompt_tokens = t.tensor([REAL_PROMPT_TOKEN_IDS])
    chosen_heads = [(0, 0), (12, 3), (23, 10)]
    real_matrices = {key: released_ssd_matrix(released_model, prompt_tokens, *key) for key in chosen_heads}
    for (layer, head), matrix in real_matrices.items():
        recent = sum(float(matrix[row, max(0, row - 3) : row + 1].abs().sum() / matrix[row].abs().sum()) for row in range(len(matrix))) / len(matrix)
        print(f"layer {layer:2d} head {head:2d}: mean share of |M| in the last 4 tokens = {recent:.2f}")
    real_matrix_path = root_dir / "chapter5_modern_architectures/exercises/part4_mamba2_ssd/media/mamba2_real_layer_matrices.png"
    plot_released_matrices(real_matrices, real_matrix_path)
    display(Image(filename=str(real_matrix_path)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/mamba2_real_layer_matrices.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The three heatmaps are three different answers; none is a uniform average. Rows are destination tokens, columns are source tokens, and each panel has its own color scale. These numbers are from the run we saved.

- **Layer 12, head 3** is local attention: a bright band along the diagonal, with 85% of each row's mass in the last 4 tokens (all of it in the last 16).
- **Layer 0, head 0** is something else: a bright first column (the token `The`, and a few early ones) plus a faint, smooth spread over everything before. Only 29% of the mass is in the last 4 tokens, and 78% in the last 16.
  That mix of a fixed anchor and a slow, long-range average is how a slowly decaying state looks as a matrix.
- **Layer 23, head 10** is neither: the colors reach only 0.016, so its output is almost switched off, and the little structure it has is vertical stripes at tokens like `The` and ` the`.
  Which earlier token a row reads depends on the content of the tokens, not only on distance. Its mass is spread out too (37% in the last 4 tokens).

Unlike softmax attention, the rows do not sum to 1: the last row sums to about 2.1 in layer 0, 22 in layer 12 and 0.03 in layer 23. The matrix describes how strongly, not what share. Try other layers and heads in the cell below.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - another layer, head and sentence

Change `TRY_LAYER` and `TRY_HEAD` (layers 0-23, heads 0-23) and, if you have the `transformers` tokenizer files cached, `TRY_TEXT`. Which heads look like a band, which like a uniform average, and which like something you have no name for?
The sentence above is used if the tokenizer is not available.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    TRY_LAYER, TRY_HEAD = 6, 5
    TRY_TEXT = None  # e.g. "The quick brown fox jumps over the lazy dog because it was bored."
    try_ids, try_strings = list(REAL_PROMPT_TOKEN_IDS), list(REAL_PROMPT_TOKEN_STRINGS)
    if TRY_TEXT is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf")
        try_ids = tokenizer(TRY_TEXT)["input_ids"]
        try_strings = [tokenizer.decode([i]) for i in try_ids]
    try_matrix = released_ssd_matrix(released_model, t.tensor([try_ids]), TRY_LAYER, TRY_HEAD)
    plt.figure(figsize=(5.5, 5.5))
    plt.imshow(try_matrix.abs().numpy(), cmap="viridis")
    plt.xticks(range(len(try_ids)), try_strings, rotation=90, fontsize=6)
    plt.yticks(range(len(try_ids)), try_strings, fontsize=6)
    plt.xlabel("source token")
    plt.ylabel("destination token")
    plt.title(f"mamba2-130m, layer {TRY_LAYER}, head {TRY_HEAD}")
    plt.colorbar(label="|M[t, s]|")
    plt.tight_layout()
    plt.show()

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
You've written one operator three ways, built the block and its cache, trained three architectures on recall, and drawn a real layer's matrix. We ran five more experiments with the same code and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a method, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing. The ranking earns one point per correctly ordered pair. There are 20 points in total. The score is for you: it isn't saved or sent anywhere.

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
## Q1. Three decays &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 1 you wrote `segment_sums`, whose entry $S[i, j]$ is the total log-decay applied between position $j$ and position $i$.

**This question changes.** The input: three per-token decays of 0.9, 0.5 and 0.25.

```diff
- segment_sums(log_decay)
+ segment_sums(t.log(t.tensor([0.9, 0.5, 0.25])))
```

**What is $\exp(S[2, 0])$, the fraction of position 0's contribution that survives to position 2?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.2 | 0.2 to 0.35 | 0.35 to 0.6 | above 0.6 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A fifth of the training &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 3 you trained the tiny Mamba-2 on delayed recall for 100 steps and it recalled every held-out bit.

**This question changes.** The training length, from 100 steps to 20.

```diff
- run_delayed_recall_experiment(steps=100)
+ run_delayed_recall_experiment(steps=20)
```

**What is the Mamba-2's held-out recall accuracy?** (Chance is 0.5.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.75 | 0.75 to 0.9 | 0.9 to 0.99 | 0.99 or above |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Sixteen times longer &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you trained Mamba-2, attention and Mamba-1 at length 32 (three seeds each) and tested them out to length 256.

**This question changes.** The test length, to 512, with the same training.

```diff
- length_generalization(make_recall_models(), [16, 32, 64, 128, 256])
+ length_generalization(make_recall_models(), [512])
```

**Rank `MAMBA2`, `ATTENTION` and `MAMBA1` by mean accuracy at length 512, lowest first, writing `=` for models within 0.05 of each other.**
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. How local is a real layer? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 4 you built the matrix of three heads of `mamba2-130m` on a 28-token sentence and measured how much of each row's mass falls on the last 4 tokens.

**This question changes.** Every one of layer 12's 24 heads, on the sentence repeated four times (112 tokens), and a window of the last 16 tokens. For each head we average, over positions 16 to 111, the share of the row's $|M|$ that falls within the last 16 tokens, and then average over heads.

```diff
- released_ssd_matrix(released_model, prompt_tokens, 12, 3)
+ released_ssd_matrix(released_model, t.tensor([REAL_PROMPT_TOKEN_IDS * 4]), 12, head)   # head = 0 .. 23
```

**What is the mean share of $|M|$ within the last 16 tokens?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.6 | 0.6 to 0.75 | 0.75 to 0.9 | above 0.9 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Cumulative sums in float32 &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 1 you computed segment sums stably, by masking and summing the log-decays between $j$ and $i$, rather than subtracting two cumulative sums.

**This question changes.** We do it the naive way instead, in float32, for 64 log-decays drawn uniformly from $(-0.5, 0)$: take `cs = cumsum(log_decay)`, add a constant $10^4$ to every entry (it cancels exactly in the difference), and use `cs[i] - cs[j]`.

```diff
- segment_sums(log_decay).exp()
+ cs = log_decay.float().cumsum(0) + 1e4
+ (cs[:, None] - cs[None, :]).masked_fill(~causal, -inf).exp()
```

**What is the largest absolute error in the decay matrix $\exp(S)$, against the exact float64 one?**

| a | b | c | d | e |
|---|---|---|---|---|
| below $10^{-6}$ | $10^{-6}$ to $10^{-4}$ | $10^{-4}$ to $10^{-2}$ | $10^{-2}$ to 1 | 1 or above |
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
    "Q3": "",  # a ranking such as "MAMBA1 = MAMBA2 < ATTENTION"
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
    "Q1": Interval("b", points=3),
    "Q2": Interval("a", points=4),
    "Q3": Ranking("MAMBA1 < MAMBA2 < ATTENTION"),
    "Q4": Interval("d", points=5),
    "Q5": Interval("c", points=5),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: three decays</summary>

$S[2, 0] = \log 0.5 + \log 0.25$, so $\exp(S[2, 0]) = 0.5 \times 0.25 =$ **0.125**. The key-run cell computes it with your `segment_sums`.

**Answer: b.**

**The mental model.** $S[i, j]$ sums the decays of the tokens *after* $j$ up to and including $i$: what happens to position $j$'s write on its way to $i$. Position 0's own decay (0.9) is applied before it writes, so it doesn't count.

If you chose c or d, you used only one of the two later decays. If you chose a, you multiplied in more decays than lie between the two positions.
</details>

<details>
<summary>Reveal - Q2: a fifth of the training</summary>

Held-out recall after 20 steps (seed 0): **0.492**, chance level. After 100 steps it was 1.000, and the state-ablated model 0.508.

**Answer: a.**

**The mental model.** Recall isn't learned gradually here. The model has to discover that one specific token's write must be kept, with a decay near 1, across the whole gap, while everything after it is ignored. Until it finds that solution it can only guess, and 20 steps aren't enough to find it.

If you chose b or c, you expected accuracy to rise smoothly with training, as it would on a task with many partial solutions.
</details>

<details>
<summary>Reveal - Q3: sixteen times longer</summary>

Mean accuracy at length 512 over seeds 0, 1 and 2 (in the key-run output below): **Mamba-1 0.50, Mamba-2 0.65, attention 1.00**.

**Answer: MAMBA1 < MAMBA2 < ATTENTION.**

**The mental model.** Attention found the WRITE token by its marker at every length in your sweep, and nothing about that depends on length. The Mamba-2 mean at 256 came from one seed that kept a decay near 1 (still near-perfect) and two at chance.
The seed that kept the bit at 256 keeps most of it at 512, so the mean stays well above Mamba-1, which had already fallen to chance by 128. The ranking at 512 is the ranking at 256.

If you put Mamba-2 equal to Mamba-1, you read its 256 result as a slow decline rather than as one seed that works and two that don't.
</details>

<details>
<summary>Reveal - Q4: how local is a real layer?</summary>

Mean share of $|M|$ within the last 16 tokens, over layer 12's 24 heads and positions 16 to 111: **0.83** (heads range from 0.17 to 1.00).

**Answer: d.**

**The mental model.** Your Part 4 heatmap of layer 12, head 3 put 85% of each row's mass on the last 4 tokens: a fast-decaying, local head. Most of layer 12's heads behave like that, so a 16-token window catches most of their mass.
But not all: a few heads keep a decay close to 1 and spread their mass far back (the head at 0.17), and those pull the mean down from near 1. A real SSM layer is a mixture of short- and long-memory heads, and that's what the scalar decay per head buys.

If you chose e, you assumed every head is as local as head 3. If you chose b or c, you expected the layer to average evenly over the past.
</details>

<details>
<summary>Reveal - Q5: cumulative sums in float32</summary>

Largest absolute error of the naive decay matrix against the exact one: **$7.9 \times 10^{-4}$**.

**Answer: c.**

**The mental model.** A float32 number near $10^4$ is stored to about $10^4 \times 6 \times 10^{-8} \approx 10^{-3}$.
Subtracting two such numbers to get a small difference keeps that absolute error, and $\exp$ turns an error of $10^{-3}$ in the exponent into a relative error of about $10^{-3}$ in a decay that is at most 1.
In a real model the cumulative sum grows with sequence length, so long sequences hit this without any added offset. That's why `segment_sums` never subtracts two cumulative sums.

If you chose a or b, you expected the offset to cancel exactly, as it would in exact arithmetic. If you chose d or e, you expected the error to blow up through the exponential; it doesn't, because the decays are at most 1.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The key runs

The cell below reruns every quiz experiment, prints the numbers the Reveals quote, and checks them against the key above. It takes about 20 seconds on CPU.

**What this quiz tested.**

- Q1: what a segment sum measures, and which decays it includes.
- Q2: whether recall is learned gradually or all at once.
- Q3: whether length generalization depends on the mechanism (a marker match, a kept state) rather than the length.
- Q4: that a real SSM layer mixes local and long-memory heads.
- Q5: why the stable segment sum exists.

**Try it yourself - reproduce one result.** In the key cell, change the window in Q4 from 16 to 4 tokens and see how far the mean drops.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    def interval_letter(value, edges):
        return "abcde"[sum(value >= edge for edge in edges)]

    q1_value = float(segment_sums(t.log(t.tensor([0.9, 0.5, 0.25])))[2, 0].exp())
    q2_value = run_delayed_recall_experiment(steps=20).mamba_accuracy
    q3_sweep = length_generalization(make_recall_models(), [512])
    q3_values = {"MAMBA2": q3_sweep["Mamba-2"]["mean"][0], "ATTENTION": q3_sweep["attention"]["mean"][0], "MAMBA1": q3_sweep["Mamba-1"]["mean"][0]}
    Q4_WINDOW = 16
    long_tokens = t.tensor([REAL_PROMPT_TOKEN_IDS * 4])
    head_shares = []
    for head in range(24):
        matrix = released_ssd_matrix(released_model, long_tokens, 12, head).abs()
        rows = range(16, matrix.shape[0])
        head_shares.append(sum(float(matrix[i, i - Q4_WINDOW + 1 : i + 1].sum() / matrix[i].sum()) for i in rows) / len(rows))
    q4_value = sum(head_shares) / len(head_shares)
    generator = t.Generator().manual_seed(0)
    q5_log_decay = -(t.rand(64, generator=generator) * 0.5)
    exact_decay = segment_sums(q5_log_decay.double()).exp()
    cs = q5_log_decay.float().cumsum(0) + 1e4
    causal = t.ones(64, 64, dtype=t.bool).tril()
    naive_decay = (cs[:, None] - cs[None, :]).masked_fill(~causal, -float("inf")).exp()
    q5_value = float((naive_decay.double() - exact_decay).abs().max())

    print(f"Q1 exp(S[2, 0]) = {q1_value:.4f}")
    print(f"Q2 recall after 20 steps = {q2_value:.3f}")
    print("Q3 accuracy at 512 (mean, min, max):", {k: (round(v["mean"][0], 3), round(v["min"][0], 3), round(v["max"][0], 3)) for k, v in q3_sweep.items()})
    print(f"Q4 mean share within the last {Q4_WINDOW} tokens = {q4_value:.3f} (heads {min(head_shares):.2f} to {max(head_shares):.2f})")
    print(f"Q5 max |naive - exact| = {q5_value:.2e}")

    measured_key = {
        "Q1": interval_letter(q1_value, (0.05, 0.2, 0.35, 0.6)),
        "Q2": interval_letter(q2_value, (0.6, 0.75, 0.9, 0.99)),
        "Q3": Ranking.from_values(q3_values, eps=0.05).key_text,
        "Q4": interval_letter(q4_value, (0.3, 0.6, 0.75, 0.9)),
        "Q5": interval_letter(q5_value, (1e-6, 1e-4, 1e-2, 1.0)),
    }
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
## Anomaly hunt

Search for regimes where an implementation that usually passes stops passing:

1. Compare stable segment sums with `cumsum[..., :, None] - cumsum[..., None, :]` after adding a large constant offset in float32.
2. Sweep chunk sizes that do not divide sequence length and verify the final cache as well as outputs.
3. Rerun `length_generalization` with a slower starting decay in `slow_memory_init` (try `dt_bias = -6`). Does the recurrent models' drop at long lengths move to longer sequences, and what happens to their accuracy at 32?
4. Increase negative `A` magnitude until float16 underflow zeros long-range transitions. Is the chunked path still close to the recurrent path in float32?

A surprising mismatch is not something to smooth over. Minimize it to a small tensor fixture and decide whether the bug is indexing, padding, precision, or an invalid claim.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Limitations

- The exact parity result covers scalar transition `A` per head, the SSD structure used by Mamba-2. It is not a claim that every general SSM has an attention dual with this algorithm.
- The trained organism is deliberately small and synthetic. It identifies a causal role for recurrent state on delayed recall, not a language-model mechanism.
- The displayed timing is for readable PyTorch on CPU. It does not reproduce the paper's 2-8x training-speed claim; that requires long sequences, optimized kernels, and matched hardware benchmarks.
- Full 219-tensor CPU parity is established for the pinned 130M release.
- Doubled-length recall is an OOD stress test. A score above chance is useful evidence, but weaker than in-distribution accuracy and sensitive to learned decay.

## Further research

Replace scalar `A` with richer structured transitions and identify exactly which duality breaks. In the length sweep, attention found the bit at every length because the WRITE token carries a marker it can match; make the marker
ambiguous (a second, different-looking write) and see whether the ranking changes. Intervene on boundary states to localize which chunks carry a recalled fact.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Fused-kernel check (needs a CUDA GPU)

The paper's speed comes from fused kernels, not from the algebra you wrote: the CPU timings above say nothing about its 2-8x training speed-up. If the optional kernels are installed (`uv sync --extra cuda-kernels`) and a CUDA
GPU is available, the next cell compares your chunked SSD with the official fused `mamba_chunk_scan_combined` on random inputs. Otherwise it prints the install line and does nothing else.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    try:
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

        fused_available = t.cuda.is_available()
    except ImportError:
        fused_available = False
    if not fused_available:
        print("The fused kernels need a CUDA GPU and the optional extra. Install with: uv sync --extra cuda-kernels")
    else:
        X_f, A_f, B_f, C_f = make_ssd_inputs(length=256, batch=2, n_heads=4, n_groups=1, head_dim=16, d_state=16, dtype=t.float32, device="cuda")
        ours, _ = ssd_chunked(X_f, A_f, B_f, C_f, 64)
        # The fused kernel takes dt and the continuous A separately and scales x by dt itself: use A = -1, dt = -log_decay.
        dt_f = -A_f
        fused = mamba_chunk_scan_combined(X_f / dt_f[..., None], dt_f, -t.ones(X_f.shape[2], device="cuda"), B_f, C_f, chunk_size=64)
        print(f"max |ours - fused kernel| = {float((ours - fused).abs().max()):.2e} (float32, length 256)")
