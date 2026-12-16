# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A memory instead of an attention matrix", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Retention in three forms", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Inside an RWKV-4 block", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "What does the memory remember?", "icon": "4-circle-fill", "subtitle": "(10%)"},
    {"title": "Where does a fixed-size memory run out?", "icon": "5-circle-fill", "subtitle": "(25%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(5%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.6] Linear Attention, RetNet and RWKV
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
Write `red → A`, then `blue → B`, then overwrite `red → C`. Ask for red. Should a memory answer A, C, or a mixture?
We ran twelve of these overwrite episodes through two memories. A kernel memory, which just adds its writes, answers the newest value on 6 of 12: it averages A and C and the tie goes the wrong way half the time.
Retention with a decay of γ = 0.5 favours recent writes and answers 12 of 12.

Then we made the memory run out of room. We trained three tiny models on the same recall task, where the model is shown between 4 and 128 key-value pairs and then asked for the value of each key: softmax attention, linear attention and retention, all with 32-dimensional states.
Softmax attention gets every query right (1.000) of the queries right at 64 pairs; linear attention, which keeps a fixed 32 × 32 memory however long the input, gets 0.484, about half.

In this section you will:

- write causal attention as a fixed-size memory, and see what that does to an overwrite;
- compute retention three ways and check that they agree;
- build an RWKV-4 block, then load the released 169M weights into it and check it against `transformers`;
- read how far back each channel of the released RWKV remembers;
- train softmax, linear and retention models at the same size on recall, and find where a fixed-size memory runs out: the signature result of the lesson.

The first four parts are NumPy toys small enough to calculate by hand. The fifth trains tiny PyTorch models, and the RWKV in Part 3 is a real released model. Everything runs on a CPU.
A recurrent state saves the growing key-value cache, but compresses it, and parallelism does not make that compression go away.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.1] Transformers from Scratch and [5.3] Mamba from Scratch.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A memory instead of an attention matrix

You'll write causal attention with a positive feature map as a fixed-size memory that is updated one token at a time, and compare it with ordinary softmax attention on an overwrite.

> ##### Learning Objectives
>
> - Implement a positive feature map and the parallel form of kernel attention
> - Implement the recurrent form, and see that its state doesn't grow with the sequence
> - Compare a kernel memory with causal softmax attention

### 2️⃣ Retention in three forms

You'll add a decay to the memory, and compute the same retention operator in parallel, recurrent and chunkwise form.

> ##### Learning Objectives
>
> - Implement retention in its three forms, and check that they agree
> - Turn a decay into the number of tokens a write survives
> - Understand why chunks make a long sequence cheaper without changing the answer

### 3️⃣ Inside an RWKV-4 block

You'll build the pieces of an RWKV-4 block (token shift, the stable weighted average, channel mixing), load the released 169M weights into it, and read how far back its channels remember.

> ##### Learning Objectives
>
> - Implement the token shift, the numerically stable WKV operator and channel mixing, and compose them into a block
> - Map the released checkpoint's parameters onto your block, and check it against `transformers`
> - Turn RWKV's raw decay parameter into a memory horizon, and compare layers

### 4️⃣ What does the memory remember?

You'll go back to the overwrite puzzle, and compare four readouts on twelve exact episodes, one of them with the values shuffled.

> ##### Learning Objectives
>
> - Generate the overwrite episodes and shuffle values as a control
> - Measure recall for kernel attention, retention and softmax
> - Explain why the readouts that tie or leak give the answers they do

### 5️⃣ Where does a fixed-size memory run out?

You'll train softmax, linear and retention models of the same size on recall and count how many pairs each can hold.

> ##### Learning Objectives
>
> - Generate multi-query associative recall, and measure recall at the queries only
> - Implement linear attention in PyTorch and check its state is d × d
> - Compare three mixers against chance and a shuffled-value control

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. Each changes one thing in a run you made, and you predict the result before you see it.

> ##### Learning Objectives
>
> - Predict how decay, memory size and length change recall
> - Name the result of this lesson that your prediction rests on
> - Find the place where your picture of fixed-size memory breaks

### ☆ Bonus

A list of what this lesson doesn't show, an anomaly hunt, open questions and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on a CPU. The first four parts take seconds. Part 3 downloads the released RWKV-4 169M checkpoint (about 0.7 GB, once), and Part 5 trains nine tiny models.
A full run of the notebook, quiz runs included, took 2 minutes 15 seconds on the CPU of a 24-core Intel Core Ultra 9 285HX laptop, with the checkpoint already downloaded.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from tqdm.auto import tqdm

chapter = "chapter5_modern_architectures"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part6_linear_attention_retnet_rwkv.tests as tests
import part6_linear_attention_retnet_rwkv.utils as utils

MAIN = __name__ == "__main__"
t.set_num_threads(min(8, t.get_num_threads()))
# The toys are float64 NumPy on the CPU, so small analytic comparisons are exact; the PyTorch models are tiny and run on the CPU too.

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A memory instead of an attention matrix
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Softmax attention forms an entire row of weights for every query. Kernel attention chooses a feature map $\phi$ and replaces $\exp(q\cdot k)$ by $\phi(q)^\top\phi(k)$. This changes the kernel; it is not an algebraic identity with softmax. For nonnegative features the normalized causal readout is
$$y_t=\frac{\phi(q_t)^\top\sum_{s\leq t}\phi(k_s)v_s^\top}{\phi(q_t)^\top\sum_{s\leq t}\phi(k_s)}.$$
The numerator state has shape `(feature, value)` and the denominator state `(feature,)`. Their size is
independent of sequence length. The full attention matrix costs quadratic storage if materialized; the states
do not. We will prove equality of two implementations of **this** kernel before comparing it with softmax.
Zero queries need a convention: return zero when the denominator is zero. Here nonnegative features make that
a genuine no-match case, not signed cancellation.

Start with three writes. With one-hot red and blue keys, the two red values occupy the same memory row. Without forgetting, the readout averages them. A readout that returns the latest red value needs some additional recency or overwrite mechanism.
The exercises distinguish these choices rather than calling every recurrence an equivalent transformer.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `positive_features`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement the positive feature map used in the linear-transformer paper: $\phi(x)=x+1$ for nonnegative inputs
and $e^x$ otherwise. Preserve every axis. Avoid evaluating `exp` on very large positive entries just because `np.where`
evaluates both branches. The exact zeros in later one-hot teaching keys are already nonnegative features; they
do not need this transformation. Applying ELU+1 to those zeros would change the kernel and introduce cross-key
similarities.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def positive_features(x):
    """ELU(x)+1, with no in-place mutation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    out = np.empty_like(np.asarray(x, dtype=float))
    mask = x >= 0
    out[mask] = x[mask] + 1
    out[~mask] = np.exp(x[~mask])
    return out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_positive_features(positive_features)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Allocate an output and fill each branch with a Boolean mask. A feature map changes the similarity function, not just the implementation.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_positive_features passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `kernel_attention_parallel`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`q,k` have shape `(time, feature)` and `v` `(time, value)`. Form the causal similarity matrix, normalize each
row by its sum, then multiply by values. Include the current write. Use zero output for a row with zero mass.
This deliberately quadratic implementation is our transparent baseline. Check time/feature shapes and reject
negative features, since the denominator convention depends on positivity. Keep the causal mask on
similarities, not on the already-averaged output.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def kernel_attention_parallel(q, k, v):
    """Causal normalized attention for supplied nonnegative features."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    q,k,v = map(np.asarray,(q,k,v))
    if q.shape != k.shape or q.ndim != 2 or v.ndim != 2 or len(v) != len(q):
        raise ValueError("Expected matching time axes and q/k feature widths")
    if np.any(q<0) or np.any(k<0):
        raise ValueError("Normalized teaching kernel requires nonnegative features")
    weights = np.tril(q @ k.T)
    mass = weights.sum(axis=1,keepdims=True)
    weights = np.divide(weights,mass,out=np.zeros_like(weights,dtype=float),where=mass>0)
    return weights @ v
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_kernel_attention_parallel(kernel_attention_parallel)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A lower-triangular matrix includes its diagonal. Use `np.divide(..., where=...)` to make the empty-match behavior explicit.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_kernel_attention_parallel passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `kernel_attention_recurrent`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Now implement the same map using $S_t=S_{t-1}+k_tv_t^\top$ and $z_t=z_{t-1}+k_t$. Each step writes **before**
reading, matching the causal diagonal above. Return `(outputs, S, z)` so the memory is inspectable. Do not
store an attention matrix or call the parallel implementation. The fixture oracle enumerates allowed source
positions independently. Causality is a semantic property: changing a future value must leave all earlier
outputs unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def kernel_attention_recurrent(q, k, v):
    """Online normalized kernel attention with a fixed-size state."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    q,k,v = map(np.asarray,(q,k,v))
    if q.shape != k.shape or q.ndim != 2 or v.ndim != 2 or len(v)!=len(q) or np.any(q<0) or np.any(k<0):
        raise ValueError("Invalid nonnegative time/feature inputs")
    state=np.zeros((k.shape[1],v.shape[1])); normalizer=np.zeros(k.shape[1]); outputs=[]
    for qt,kt,vt in zip(q,k,v):
        state += np.outer(kt,vt)
        normalizer += kt
        denom=qt @ normalizer
        outputs.append(qt @ state / denom if denom>0 else np.zeros(v.shape[1]))
    return np.asarray(outputs).reshape(len(q),v.shape[1]),state,normalizer
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_kernel_attention_recurrent(kernel_attention_recurrent)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The outer product writes a value vector into each key feature. A dot product `q @ S` reads those rows back.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_kernel_attention_recurrent passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `causal_softmax_attention`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement row-wise softmax of $q_tk_s^\top/\tau$ for $s\leq t$. Subtract the allowed-row maximum before
exponentiating and reject nonpositive temperature. Here `temperature` absorbs any dimension scaling: the task
uses one-hot keys, so we keep the scale explicit. A repeated identical key receives the same content score at
both positions. Softmax can sharpen content similarity, but it cannot choose the latest duplicate without a
positional signal.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def causal_softmax_attention(q, k, v, temperature=1.0):
    """Stable causal softmax baseline, with no future leakage."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if temperature<=0:
        raise ValueError("temperature must be positive")
    out=[]
    for t,qt in enumerate(q):
        scores=qt @ k[:t+1].T / temperature
        weights=np.exp(scores-scores.max())
        out.append(weights @ v[:t+1] / weights.sum())
    return np.asarray(out)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_causal_softmax_attention(causal_softmax_attention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Slice keys and values to the current prefix before taking the maximum. Masking after a full softmax gives the wrong normalization.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_causal_softmax_attention passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Inspect the first memory row

**Make a prediction first:** you write red → A, then blue → B, then red → C into the kernel memory, and read red. Does it return A, C, or a mixture?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

q=np.array([[1.,0.],[0.,1.],[1.,0.]])
v=np.eye(3)
reads,state,z=kernel_attention_recurrent(q,q,v)
display(pd.DataFrame(reads,index=["red→A","blue→B","red→C"],columns=["A","B","C"]))
fig,ax=plt.subplots(figsize=(7,3))
ax.plot(reads[:,0],label="old red value A");ax.plot(reads[:,2],label="new red value C")
ax.plot(kernel_attention_recurrent(q,q,np.zeros_like(v))[0][:,0],label="zero-value control",linestyle="--")
ax.set(xlabel="write index",ylabel="readout coefficient",title="A repeated key accumulates both values")
ax.legend();fig.tight_layout();plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_5_6_01.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

After the third write the red readout gives A and C equal weight. The zero-value control stays zero. This is accumulation, not a learned overwrite policy. The displayed entries are coefficients, not sampled language tokens.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

Parallel and recurrent kernel attention agree when the kernel, causal diagonal and normalization agree. Equality does not imply equivalence to softmax; it also does not solve conflicting writes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Retention in three forms
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Retention replaces an undamped sum by an exponentially weighted outer-product state. For real-valued supplied queries and keys, our single-head core is
$$S_t=\gamma S_{t-1}+k_tv_t^\top,\qquad y_t=q_t^\top S_t.$$
Expanding the recurrence gives $y_t=\sum_{s\leq t}\gamma^{t-s}(q_t^\top k_s)v_s$. Unlike the positive
normalized attention above, this is an **unnormalized** bilinear operator and allows signed keys. Do not
smuggle a softmax or row denominator into it. The original RetNet also uses positional complex rotations,
multiple decays, normalization and learned gates; we build the real core here, and Part 5 trains it.

A chunk is not a reset. At the beginning of a block, the previous state contributes to every within-block read, with an extra power of gamma at each step. By comparing non-divisible chunk lengths we can catch the common off-by-one and forgotten-carry errors.
The final state has to match too: otherwise two implementations can agree on today's output and diverge at the next token.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `retention_parallel`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Inputs are `(time, key)` queries/keys and `(time, value)` values. Materialize the causal decay matrix
$D_{ts}=\gamma^{t-s}$ for $s\leq t$ and zero otherwise; return `((q @ k.T) * D) @ v`. Restrict gamma to `[0,1]`.
Gamma zero retains only the current write; gamma one is undamped accumulation. Avoid raising zero to negative
powers in a masked array. These endpoint tests are better than checking a single random tensor.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def retention_parallel(q, k, v, gamma):
    """Unnormalized real retention with causal exponential weights."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not 0<=gamma<=1:
        raise ValueError("gamma must lie in [0,1]")
    T=len(q);lag=np.arange(T)[:,None]-np.arange(T)[None,:]
    decay=np.where(lag>=0,gamma**np.maximum(lag,0),0.0)
    return ((q @ k.T)*decay) @ v
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_retention_parallel(retention_parallel)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Compute integer lags, clip them before exponentiation, and separately zero the upper triangle.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_retention_parallel passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `retention_recurrent`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return `(outputs, final_state)`. If an initial `(key,value)` matrix is supplied, copy it so a continuation
does not mutate the caller's saved state. Decay the old state, add the current outer product, then read. This
ordering gives the diagonal coefficient one. Test a continuation against a hand-enumerated history, not merely
against another recurrence. Signed cancellation is valid here because no normalization divides by the
query–key sum.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def retention_recurrent(q, k, v, gamma, initial=None):
    """Read and return a retained state, including continuation support."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not 0<=gamma<=1:
        raise ValueError("gamma must lie in [0,1]")
    S=np.zeros((k.shape[1],v.shape[1])) if initial is None else np.array(initial,dtype=float,copy=True)
    out=[]
    for qt,kt,vt in zip(q,k,v):
        S=gamma*S+np.outer(kt,vt)
        out.append(qt @ S)
    return np.asarray(out).reshape(len(q),v.shape[1]),S
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_retention_recurrent(retention_recurrent)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

One state update corresponds to one new time index. The initial carry has exponent `t+1`, while the current write has exponent zero.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_retention_recurrent passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `retention_chunkwise`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Use chunk-local similarities for within-block writes and a carried state for the prefix. For local index $i$,
incoming state contributes $\gamma^{i+1}q_i^\top S_{in}$. The outgoing state is
$\gamma^B S_{in}+\sum_j\gamma^{B-1-j}k_jv_j^\top$. Return output and state for arbitrary positive chunk sizes,
including a short final chunk. Do not call the recurrent implementation; the purpose is to derive the carry
powers independently.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def retention_chunkwise(q, k, v, gamma, chunk_size):
    """Parallel within chunks, recurrent between chunks; return final state."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if chunk_size<1 or not 0<=gamma<=1:
        raise ValueError("Positive chunk and valid decay required")
    S=np.zeros((k.shape[1],v.shape[1]));outs=[]
    for start in range(0,len(q),chunk_size):
        qc,kc,vc=q[start:start+chunk_size],k[start:start+chunk_size],v[start:start+chunk_size]
        B=len(qc);lag=np.arange(B)[:,None]-np.arange(B)[None,:]
        D=np.where(lag>=0,gamma**np.maximum(lag,0),0.)
        outs.append(((qc@kc.T)*D)@vc+(qc@S)*gamma**np.arange(1,B+1)[:,None])
        S=gamma**B*S+kc.T @ (vc*gamma**np.arange(B-1,-1,-1)[:,None])
    return np.concatenate(outs),S
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_retention_chunkwise(retention_chunkwise)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write the formula for a two-token chunk on paper. The first token sees gamma times incoming memory, not the un-decayed memory.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_retention_chunkwise passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `decay_horizon`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Convert each decay to a readable horizon using $\lceil\log(\epsilon)/\log(\gamma)\rceil$. Gamma zero has
horizon one (only the current write survives); gamma one has infinite horizon. This is a coefficient
threshold, not an effective language-model context window. A learned key or readout may amplify or cancel the
contribution. Keeping this distinction matters when interpreting per-head decay spectra.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def decay_horizon(gammas, remaining=0.01):
    """Smallest integer lag whose retained coefficient is at most remaining."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    g=np.asarray(gammas,dtype=float)
    if np.any((g<0)|(g>1)) or not 0<remaining<1:
        raise ValueError("Invalid decay or threshold")
    out=np.full(g.shape,np.inf);out[g==0]=1
    mask=(g>0)&(g<1)
    out[mask]=np.ceil(np.log(remaining)/np.log(g[mask]))
    return out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_decay_horizon(decay_horizon)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Treat exact endpoints separately before taking logarithms. A horizon is about a specified attenuation threshold.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_decay_horizon passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One operator, three implementations

**Make a prediction first:** the chunked form works in blocks of two tokens and carries the state between blocks. Will its output match the parallel form to about 1e-6, or to about 1e-15?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

q=np.array([[1.,0.],[0.,1.],[1.,0.],[1.,1.],[0.,1.]])
k=q.copy();v=np.arange(10.).reshape(5,2)/10
parallel=retention_parallel(q,k,v,.7)
recurrent,state=retention_recurrent(q,k,v,.7)
chunked,last=retention_chunkwise(q,k,v,.7,2)
display(pd.DataFrame({"parallel":parallel[:,0],"recurrent":recurrent[:,0],"chunked":chunked[:,0],"reset-at-every-token control":retention_parallel(q,k,v,0)[:,0]}))
fig,ax=plt.subplots(figsize=(7,3))
for gamma in [.3,.7,.95]:ax.plot(gamma**np.arange(16),label=f"decay {gamma}")
ax.plot(np.r_[1.,np.zeros(15)],label="no-memory control",linestyle="--")
ax.set(xlabel="lag",ylabel="write coefficient",title="Multiple retention heads remember different lags");ax.legend();fig.tight_layout();plt.show()
print("parallel/recurrent max error",np.max(np.abs(parallel-recurrent)))
print("parallel/chunked max error",np.max(np.abs(parallel-chunked)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_5_6_02.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The first three table columns agree up to float64 rounding: the largest difference between the parallel and the chunked form is 2.2e-16, so it matches to about 1e-15, not 1e-6. The reset control loses older writes.
Slow decay retains longer coefficients, but says nothing by itself about trained retrieval accuracy. Multiple heads can carry different gammas; mixing them is learned in the full model.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

Retention is an unnormalized decaying bilinear map. Chunking changes the schedule, not its function; resetting memory changes the function. Coefficient horizons should not be advertised as measured model context lengths.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Inside an RWKV-4-style block
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
RWKV is not just retention with a different name. Its time-mixing module combines a token shift, channel-specific weighted histories, a special current-token bonus and a receptance gate.
Its channel-mixing module uses a squared-ReLU expansion and another receptance. We'll implement these operations with supplied weights, compose one pre-normalized residual block, and then load a real one.

For each channel, let $a,b$ store the numerator and denominator of previous writes, $d\in(0,1]$ their decay
and $u$ the current-token bonus. Before the update the output is $(a+e^{u+k_t}v_t)/(b+e^{u+k_t})$; afterwards
$a\leftarrow da+e^{k_t}v_t$ and $b\leftarrow db+e^{k_t}$. Direct exponentials overflow for large keys. Keep a
shared log scale $p$ so stored `a,b` remain scaled, and use maxima to change scale without changing their
ratio. The current bonus affects the read, not the stored history.

The exercises use `(time,channel)` arrays and distinct key/value/receptance projection matrices. The released checkpoint stores the decay as a raw parameter $w$ with $d=\exp(-\exp(w))$, which keeps $d$ in $(0,1)$ whatever value gradient descent reaches.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `time_mix`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return `mix*x + (1-mix)*previous_x`. `mix` broadcasts over channels; time zero uses a zero previous vector. The shift is causal: `np.roll` alone wraps the last token into the first and leaks future information.
Test the two endpoint mixes as well as a nonuniform channel mix. RWKV learns different mixes for key, value and receptance, so this operation is used more than once.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def time_mix(x, mix):
    """Mix current and previous token, with zero initial previous input."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    previous=np.concatenate([np.zeros_like(x[:1]),x[:-1]],axis=0)
    return mix*x+(1-mix)*previous
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_time_mix(time_mix)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Concatenate an explicit zero row with all but the final input row.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_time_mix passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rwkv_wkv`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return the full `(time,channel)` weighted-value sequence. `decay` and `bonus` broadcast over channels.
Maintain scaled numerator `a`, denominator `b`, and log scale `p`, initially zero, zero and negative infinity.
For the read use `max(p, bonus+k)`; for the update use `max(p+log(decay), k)`. Reject decay outside `(0,1]`. A
fixture with keys near 1000 must remain finite. Do not apply the current-token bonus to memory storage.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rwkv_wkv(keys, values, decay, bonus):
    """Stable channelwise RWKV-4 WKV read and update."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    decay=np.asarray(decay)
    if np.any((decay<=0)|(decay>1)):
        raise ValueError("decay must be in (0,1]")
    a=np.zeros(values.shape[1]);b=np.zeros_like(a);p=np.full_like(a,-np.inf);out=[]
    for key,value in zip(keys,values):
        r=bonus+key;scale=np.maximum(p,r)
        old=np.exp(p-scale);new=np.exp(r-scale)
        out.append((old*a+new*value)/(old*b+new))
        next_scale=np.maximum(p+np.log(decay),key)
        old=np.exp(p+np.log(decay)-next_scale);new=np.exp(key-next_scale)
        a=old*a+new*value;b=old*b+new;p=next_scale
    return np.asarray(out)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rwkv_wkv(rwkv_wkv)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Rescale numerator and denominator together. Subtracting the same maximum from all log weights preserves a weighted average.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_rwkv_wkv passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rwkv_channel_mix`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`xk,xr` are already shifted/mixed `(time,model)` inputs, `Wk` is `(model,hidden)`, `Wv` `(hidden,model)` and `Wr` `(model,model)`. Compute `sigmoid(xr@Wr) * (relu(xk@Wk)**2 @ Wv)`.
Do not square negative preactivations before rectifying: that would turn suppressed features into positive ones. This is a channel transformation, not a time-memory update.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rwkv_channel_mix(xk, xr, Wk, Wv, Wr):
    """Squared-ReLU channel expansion with a receptance gate."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    receptance=1/(1+np.exp(-(xr@Wr)))
    hidden=np.maximum(xk@Wk,0)**2
    return receptance*(hidden@Wv)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rwkv_channel_mix(rwkv_channel_mix)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

With a zero receptance matrix the sigmoid gate is exactly one half, which makes a useful hand calculation.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_rwkv_channel_mix passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rwkv_block`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compose the taught operations with explicit supplied weights. The dictionary contains `mix_k,mix_v,mix_r,mix_ck,mix_cr,decay,bonus,K,V,R,O,CK,CV,CR`.
Use featurewise layer normalization with epsilon `1e-5`, then a time-mixing residual, then a newly normalized
channel-mixing residual. The dictionary may also hold the layer norms' scale and bias as `ln1_w, ln1_b, ln2_w, ln2_b` (identity when they are absent). Keep both residual additions visible: a zero output projection must make its branch an
identity, regardless of the hidden state.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rwkv_block(x, weights):
    """One pre-normalized RWKV-4-style time/channel residual block."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    w=weights
    def norm(z,scale,bias):
        return (z-z.mean(-1,keepdims=True))/np.sqrt(z.var(-1,keepdims=True)+1e-5)*w.get(scale,1.0)+w.get(bias,0.0)
    z=norm(x,"ln1_w","ln1_b")
    k=time_mix(z,w["mix_k"])@w["K"]
    v=time_mix(z,w["mix_v"])@w["V"]
    r=1/(1+np.exp(-(time_mix(z,w["mix_r"])@w["R"])))
    y=x+(r*rwkv_wkv(k,v,w["decay"],w["bonus"]))@w["O"]
    z=norm(y,"ln2_w","ln2_b")
    return y+rwkv_channel_mix(time_mix(z,w["mix_ck"]),time_mix(z,w["mix_cr"]),w["CK"],w["CV"],w["CR"])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rwkv_block(rwkv_block)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The layer normalization after the time residual sees the updated stream. Use the branch-zero tests to isolate composition errors.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_rwkv_block passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does a current-token bonus do?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

keys=np.zeros((5,1));values=np.array([[1.],[0.],[0.],[0.],[2.]])
fig,ax=plt.subplots(figsize=(7,3))
for bonus in [0.,2.]:ax.plot(rwkv_wkv(keys,values,.8,bonus)[:,0],marker="o",label=f"bonus {bonus}")
ax.plot(rwkv_wkv(keys,np.zeros_like(values),.8,0)[:,0],label="zero-value control",linestyle="--")
ax.set(xlabel="token index",ylabel="weighted value",title="The current bonus changes a read, not the stored past");ax.legend();fig.tight_layout();plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_5_6_03.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The current value has more influence when its bonus is larger. At token zero both nonzero paths return the same value because there is no competing history. This is a hand-specified scalar channel, not an RWKV checkpoint generation.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `load_rwkv4_block`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

The released RWKV-4 169M checkpoint stores each block's parameters under Hugging Face names. Write `load_rwkv4_block(state_dict, layer)`, which returns the dictionary `rwkv_block` expects, as float64 NumPy arrays. The names are:

| `rwkv_block` | checkpoint, under `rwkv.blocks.{layer}.` |
| --- | --- |
| `mix_k`, `mix_v`, `mix_r` | `attention.time_mix_key`, `attention.time_mix_value`, `attention.time_mix_receptance` (shape `(1, 1, d)`) |
| `decay`, `bonus` | `attention.time_decay` (the raw parameter $w$: the decay is $\exp(-\exp(w))$), `attention.time_first` |
| `K`, `V`, `R`, `O` | `attention.key.weight`, `.value.weight`, `.receptance.weight`, `.output.weight` |
| `mix_ck`, `mix_cr` | `feed_forward.time_mix_key`, `feed_forward.time_mix_receptance` |
| `CK`, `CV`, `CR` | `feed_forward.key.weight`, `.value.weight`, `.receptance.weight` |
| `ln1_w`, `ln1_b`, `ln2_w`, `ln2_b` | `ln1.weight`, `ln1.bias`, `ln2.weight`, `ln2.bias` |

A PyTorch `Linear` stores its weight as `(out, in)` and computes `x @ W.T`, while `rwkv_block` multiplies `x @ W`. The mixes are stored with two leading size-one axes; return them as vectors of shape `(d,)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def load_rwkv4_block(state_dict, layer):
    """Map one block of the released checkpoint onto the dictionary that rwkv_block takes (float64 NumPy)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    prefix = f"rwkv.blocks.{layer}."

    def get(name):
        return np.asarray(state_dict[prefix + name].detach().cpu().numpy(), dtype=np.float64)

    weights = dict(
        mix_k=get("attention.time_mix_key").reshape(-1),
        mix_v=get("attention.time_mix_value").reshape(-1),
        mix_r=get("attention.time_mix_receptance").reshape(-1),
        decay=np.exp(-np.exp(get("attention.time_decay"))),
        bonus=get("attention.time_first"),
        mix_ck=get("feed_forward.time_mix_key").reshape(-1),
        mix_cr=get("feed_forward.time_mix_receptance").reshape(-1),
    )
    for ours, theirs in dict(K="attention.key", V="attention.value", R="attention.receptance", O="attention.output",
                             CK="feed_forward.key", CV="feed_forward.value", CR="feed_forward.receptance").items():
        weights[ours] = get(theirs + ".weight").T
    for ours, theirs in dict(ln1_w="ln1.weight", ln1_b="ln1.bias", ln2_w="ln2.weight", ln2_b="ln2.bias").items():
        weights[ours] = get(theirs)
    return weights
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_load_rwkv4_block(load_rwkv4_block)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Build every entry with one helper that reads `state_dict[prefix + name]`, converts to float64 and detaches. Then the work is only the three conversions in the table: transpose the weight matrices, flatten the mixes, and turn `time_decay` into `exp(-exp(w))`.
If your block's output is far from the checkpoint's, the decay and the transposes are the usual suspects.
</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_load_rwkv4_block passed!`. The test uses a tiny made-up state dictionary with the checkpoint's names, so it needs no download.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the real thing. The next cell loads RWKV-4 169M (the first run downloads about 0.7 GB), maps blocks 1 to 4 into your `rwkv_block`, one at a time, and compares each output with the same block inside `transformers`, on a 16-token prompt.
Each block's input is the hidden state that `transformers` itself feeds to it, which is the previous block's output.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

state_dict, hf_model = utils.load_rwkv_state_dict()
tokenizer = utils.load_rwkv_tokenizer()
PROMPT = "The quick brown fox jumps over the lazy dog. Then, after a long pause, it sat down and slept."
ids = tokenizer(PROMPT, return_tensors="pt").input_ids[:, :16]
with t.no_grad():
    hidden_states = hf_model(ids, output_hidden_states=True).hidden_states
for layer in (1, 2, 3, 4):
    mine = rwkv_block(hidden_states[layer - 1][0].double().numpy(), load_rwkv4_block(state_dict, layer))
    theirs = hidden_states[layer][0].double().numpy()
    print(f"block {layer}: largest |difference| {np.abs(mine - theirs).max():.2e}   (output scale {np.abs(theirs).max():.1f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">block 1: largest |difference| 2.62e-05   (output scale 196.2)
block 2: largest |difference| 5.04e-05   (output scale 267.6)
block 3: largest |difference| 8.09e-05   (output scale 365.4)
block 4: largest |difference| 2.13e-04   (output scale 548.6)</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

Your float64 NumPy block and the released model's block agree to at most 2e-4 on activations of size 200 to 550, a relative difference of about 4e-7. That is the rounding of `transformers`' float32 arithmetic, not a different computation.
A wrong decay, a missed transpose or an omitted layer-norm scale would give differences of the order of the activations themselves.
The hidden states of this model are large (hundreds), because RWKV doesn't normalise the residual stream; each layer norm sees them first.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `channel_memory_horizon`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `channel_memory_horizon(time_decay, remaining=0.01)`: for each channel, the smallest whole number of tokens after which a write's weight is at most `remaining`, given RWKV's raw decay parameter $w$ (so the decay per token is $d=\exp(-\exp(w))$ and the weight after $n$ tokens is $d^n=\exp(-n\,e^w)$).

You could call `decay_horizon(np.exp(-np.exp(w)))`. Don't: for a channel with a very slow decay, $d$ rounds to exactly 1 in floating point and the horizon becomes infinite. Take the logarithm by hand instead, which is exact:
$n=\lceil \log(\text{remaining})/\log d \rceil$ with $\log d=-e^w$. This is a coefficient threshold, not an effective context length: a large key or a readout can amplify an old write.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def channel_memory_horizon(time_decay, remaining=0.01):
    """Tokens until a write's weight in each RWKV channel is at most `remaining`, from the raw decay parameter."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    w = np.asarray(time_decay, dtype=np.float64)
    if not 0 < remaining < 1:
        raise ValueError("remaining must be in (0, 1)")
    return np.ceil(-np.log(remaining) / np.exp(w))
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_channel_memory_horizon(channel_memory_horizon)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

$\log d = -e^{w}$, so $d^n \le \text{remaining}$ means $n \ge -\log(\text{remaining})/e^{w}$. Round up.
</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_channel_memory_horizon passed!`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** across the 12 layers of RWKV-4 169M, will the channels of the early layers or of the late layers remember further back?

The next cell computes every channel's horizon (the lag at which its weight on an old write falls below 1%) in every layer, and plots one histogram line per layer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

horizons = {layer: channel_memory_horizon(state_dict[f"rwkv.blocks.{layer}.attention.time_decay"].numpy()) for layer in range(12)}
utils.plot_channel_horizons(horizons, "RWKV-4 169M: how far back does each channel remember?")
for layer in (0, 3, 6, 9, 11):
    h = horizons[layer]
    print(f"layer {layer:2d}: median horizon {np.median(h):9.1f} tokens, shortest {h.min():7.1f}, longest {h.max():12.1f}, channels over 1000 tokens: {int((h > 1000).sum())}/{len(h)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/channel_horizons.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer  0: median horizon       3.0 tokens, shortest     1.0, longest   21903996.0, channels over 1000 tokens: 24/768
layer  3: median horizon      23.5 tokens, shortest     2.0, longest    9130944.0, channels over 1000 tokens: 6/768
layer  6: median horizon     252.0 tokens, shortest     2.0, longest      15556.0, channels over 1000 tokens: 17/768
layer  9: median horizon     501.0 tokens, shortest     1.0, longest       1360.0, channels over 1000 tokens: 8/768
layer 11: median horizon     470.0 tokens, shortest     1.0, longest       2313.0, channels over 1000 tokens: 11/768</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

Late layers remember further back. The median channel forgets a write after 3 tokens in layer 0, 23.5 in layer 3, 252 in layer 6, and between about 450 and 520 tokens in layers 7 to 11 (501 in layer 9, 470 in layer 11).
Every layer also has a few channels that outlast 1,000 tokens, and layer 0 has one with a horizon of almost 22 million tokens: in practice a channel that never decays.
A horizon is where a write's weight drops below 1%, not how far back the model can use information, and we haven't checked what these long channels carry.
</details>

**Try it yourself.** Type a prompt into the real RWKV and see which channels of one layer still hold its **first token** at the end. In a channel, the first token's share of the final read is its weight $e^{k_0}d^{T-2}$ divided by the sum of all the weights.
Change `PLAY_PROMPT` or `PLAY_LAYER` (1 to 11), one at a time.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_PROMPT = "The quick brown fox jumps over the lazy dog. Then, after a long pause, it sat down and slept."
PLAY_LAYER = 11
play_ids = tokenizer(PLAY_PROMPT, return_tensors="pt").input_ids[:, :64]
with t.no_grad():
    play_hidden = hf_model(play_ids, output_hidden_states=True).hidden_states[PLAY_LAYER - 1][0].double().numpy()
play_w = load_rwkv4_block(state_dict, PLAY_LAYER)
play_z = (play_hidden - play_hidden.mean(-1, keepdims=True)) / np.sqrt(play_hidden.var(-1, keepdims=True) + 1e-5) * play_w["ln1_w"] + play_w["ln1_b"]
play_k = time_mix(play_z, play_w["mix_k"]) @ play_w["K"]
last = len(play_k) - 1
log_weights = play_k[:last] + (last - 1 - np.arange(last))[:, None] * np.log(play_w["decay"])
log_weights = np.vstack([log_weights, play_w["bonus"] + play_k[last]])
share = np.exp(log_weights - log_weights.max(0))
share = (share / share.sum(0))[0]
best = np.argsort(-share)[:5]
print(f"layer {PLAY_LAYER}, {len(play_k)} tokens: the five channels holding the first token best (channel: share of the final read, horizon in tokens):")
print({int(c): (round(float(share[c]), 3), float(horizons[PLAY_LAYER][c])) for c in best})
print(f"channels with more than 1% of their read on the first token: {int((share > 0.01).sum())}/768")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer 11, 23 tokens: the five channels holding the first token best (channel: share of the final read, horizon in tokens):
{80: (0.961, 728.0), 381: (0.823, 623.0), 563: (0.81, 825.0), 573: (0.802, 604.0), 290: (0.789, 851.0)}
channels with more than 1% of their read on the first token: 612/768</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

After 23 tokens, 612 of the 768 channels of layer 11 still put more than 1% of their read on the first token. That isn't surprising when the median horizon is 470 tokens: nothing has had time to decay.
The five best channels put 0.79 to 0.96 on it, and their horizons (604 to 851 tokens) are long but not the longest of the layer (2,313): how much the first token matters depends on its key as well as on the decay.
Change `PLAY_LAYER` to 1 and see how the count changes; then change the prompt.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- The RWKV-4 block is a token shift, a numerically stable weighted average (WKV) with a current-token bonus, a receptance gate, and a squared-ReLU channel mix. Your NumPy block reproduces the released model's blocks to at most 2e-4 (a relative 4e-7) on blocks 1 to 4.
- The checkpoint's raw decay parameter is $w$ with $d=\exp(-\exp(w))$. Computing horizons from $w$ directly stays exact where $d$ itself rounds to 1.
- Memory horizons grow with depth in this model: the median channel forgets after 3 tokens in layer 0 and after about 450 to 520 tokens in layers 7 to 11. Every layer keeps a few channels that outlast 1,000 tokens.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ What does the memory remember?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now return to the overwrite puzzle. We freeze twelve three-write episodes: old red value A, B, C or D; a blue distractor; and a different new red value.
All ordered unequal old/new value pairs occur once, so tie-breaking cannot favor the newest value systematically. Keys are exact one-hot tags. Each episode is a deterministic unit illustration, not a training/test benchmark.

Compare four readouts on the same writes and query: undamped normalized kernel attention, retention with gamma
0.5, softmax content attention with temperature 0.1 and retention after shuffling the values. Decode by `argmax`,
with NumPy's first-index tie rule. We care about both the token and the underlying coefficients: an answer can
be correct because of a tie rule. Shuffled values are a broken-binding control, not another memory
architecture.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `last_write_episodes`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return a list of dictionaries containing `keys` `(3,2)`, `values` `(3,n_values)`, `query` `(2,)` and integer `answer`. Keys are red, blue, red. For each ordered old/new pair, choose the distractor `(old+1)%n_values`. The target is the newest red value.
Require at least two values. This explicit generator lets you inspect every evaluation item rather than relying on an opaque task helper.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def last_write_episodes(n_values=4):
    """Enumerate all unequal old/new value pairs with a distractor."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if n_values<2:
        raise ValueError("Need at least two values")
    episodes=[]
    for old in range(n_values):
        for new in range(n_values):
            if old==new:continue
            episodes.append(dict(keys=np.array([[1.,0.],[0.,1.],[1.,0.]]),values=np.eye(n_values)[[old,(old+1)%n_values,new]],query=np.array([1.,0.]),answer=new))
    return episodes
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_last_write_episodes(last_write_episodes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Enumerate ordered pairs, not combinations. We need both directions to expose the argmax tie rule.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_last_write_episodes passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `shuffle_values`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Copy the input and permute time rows using a local NumPy generator. Preserve each complete value vector, its multiset and the original array. This control can coincidentally keep an answer correct; report its actual value rather than insisting it be zero.
A shuffle is not guaranteed to have no fixed points.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shuffle_values(values, seed=0):
    """Break key/value binding by permuting complete value rows."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    order=np.random.default_rng(seed).permutation(len(values))
    return np.array(values[order],copy=True)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_shuffle_values(shuffle_values)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Shuffle row indices once. Shuffling each value channel separately creates invalid mixtures rather than a broken-binding control.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_shuffle_values passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `recall_accuracy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`scores` has shape `(episodes,values)` and `answers` `(episodes,)`. Return correct count divided by the number of episodes. Reject an empty cohort or inconsistent axes. `np.argmax` chooses the first maximum; keep this rule fixed.
The complete score table will reveal ties, so an apparently successful result cannot hide ambiguity behind a single percentage.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def recall_accuracy(scores, answers):
    """Top-1 accuracy with first-index tie breaking and explicit denominator."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores=np.asarray(scores);answers=np.asarray(answers)
    if scores.ndim!=2 or len(scores)==0 or answers.shape!=(len(scores),) or not np.isfinite(scores).all() or np.any((answers<0)|(answers>=scores.shape[1])):
        raise ValueError("Invalid recall cohort")
    return float(np.mean(scores.argmax(-1)==answers))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_recall_accuracy(recall_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The denominator is all twelve episodes, including ties and failures. Do not filter to cases a method already answers correctly.

</details>

<details>
<summary>Expected output</summary>

The independent fixture should print `All tests in test_recall_accuracy passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result — twelve overwrite queries
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

episodes=last_write_episodes();names=["kernel average","retention γ=.5","softmax content","shuffled bindings"]
all_scores={name:[] for name in names};rows=[]
for index,e in enumerate(episodes):
    qs=np.repeat(e["query"][None,:],3,axis=0);k,v=e["keys"],e["values"]
    scores=[kernel_attention_parallel(qs,k,v)[-1],retention_parallel(qs,k,v,.5)[-1],causal_softmax_attention(qs,k,v,.1)[-1],retention_parallel(qs,k,shuffle_values(v,index),.5)[-1]]
    rows.append({"old":chr(65+v[0].argmax()),"new/target":chr(65+e["answer"]),**{name:chr(65+score.argmax()) for name,score in zip(names,scores)}})
    for name,score in zip(names,scores):all_scores[name].append(score)
answers=np.array([e["answer"] for e in episodes]);accuracies=[recall_accuracy(np.array(all_scores[name]),answers) for name in names]
display(pd.DataFrame(rows))
fig,axes=plt.subplots(1,2,figsize=(12,4))
axes[0].bar(names,accuracies)
axes[0].set(ylim=(0,1.05),ylabel="correct / 12 episodes",title="Latest-write recall on the exact frozen cohort")
axes[0].tick_params(axis="x",rotation=25)
matrix=np.array([all_scores[name][0] for name in names])
im=axes[1].imshow(matrix,aspect="auto",cmap="viridis")
axes[1].set(xticks=range(4),xticklabels=list("ABCD"),yticks=range(4),yticklabels=names,xlabel="answer value",
            title="Episode 0: coefficients, including the broken-binding control")
fig.colorbar(im,ax=axes[1],label="readout coefficient")
fig.tight_layout();plt.show()
print(dict(zip(names,accuracies)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_5_6_04.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Undamped kernel attention ties old and new red values, so its exact-cohort accuracy is one half under the
first-index tie rule. Retention weights the newest red write more. Softmax distinguishes red from blue but cannot
distinguish identical red keys by recency here. The shuffled condition may retain some answers by coincidence;
its measured bar is the control. These are consequences of the explicit equations on twelve items.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Interpreting the result

The measured accuracies are 6/12 for the kernel average, 12/12 for retention, 9/12 for softmax and 6/12 for
the shuffled bindings. Why does content softmax beat the kernel average despite assigning identical
scores to both red writes? Its tiny but nonzero blue weight sometimes adds to the newest red value, breaking
three otherwise-wrong ties. Inspect the actual coefficients and answer identities. This is distractor-value
overlap, not a learned recency rule; excluding those episodes after seeing the result would change the cohort.

Fixed-state memory size and successful recall are different questions. Query/key geometry controls
interference between different keys; decay controls competition between different times. Content-only softmax
has its own duplicate-key ambiguity. Part 5 tests the same question with trained models, where nothing is hand-set.

## Summary of 4️⃣

- On the twelve overwrite episodes the kernel average gets 6 right, retention (γ = 0.5) 12, softmax content attention 9 and shuffled bindings 6.
- Equal weights on old and new writes make the answer a tie that `argmax` breaks by index; decay is what breaks it by recency.
- The twelve episodes are an exact illustration, not a benchmark: Part 5 asks the same question of trained models.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

**Make a prediction first:** retention with γ = 1 forgets nothing. On the first episode (red → A, blue → B, red → C), what will it return for a query of red?

Run the cell, then change **one** thing: `play_gamma` back to 0.5, or `play_query` to blue `[0., 1.]`. Does forgetting help when blue's only write is older?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_gamma=1.0
e=last_write_episodes()[0]
play_query=np.array([1.,0.])  # red; change only one condition at a time
q=np.repeat(play_query[None,:],3,axis=0)
display(pd.DataFrame({
    "retention":retention_parallel(q,e["keys"],e["values"],play_gamma)[-1],
    "kernel baseline":kernel_attention_parallel(q,e["keys"],e["values"])[-1],
    "zero-write control":retention_parallel(q,e["keys"],np.zeros_like(e["values"]),play_gamma)[-1],
},index=list("ABCD")))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Where does a fixed-size memory run out?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The twelve episodes in Part 4 had two red writes and a blue one. Real recall asks a memory to hold dozens of pairs at once. Here is why that's hard for a fixed-size memory.

A linear-attention memory is a $d\times d$ matrix. Writing a pair adds the outer product $\phi(k)\,v^\top$, and reading with a query $\phi(q)$ returns $\phi(q)^\top S$.
If the keys are orthogonal, a read returns exactly the value written under that key, and a $d$-dimensional space holds at most $d$ orthogonal keys.
Write a third key $(1,1)/\sqrt2$ into a memory of two orthogonal keys $e_1, e_2$ and a read for $e_1$ returns $v_1 + v_3/\sqrt2$: the third value leaks in. Past $d$ pairs, keys collide.
Softmax attention doesn't have this limit, because it keeps every key and value and pays for it with a cache that grows with the sequence.

The task is multi-query associative recall (the recall task of the Zoology and Based papers). A sequence writes $P$ pairs, each a key (one of 256) with a value (one of 16), and then asks for the value of every stored key, in a random order.
Each position shows one pair, or just a key and a "?" at a query.
The model is one residual block around a mixer (softmax attention, linear attention or retention), with 32-dimensional states, about 13,000 parameters for each of the three. With 16 values, guessing gets 1/16 = 0.0625.

**Make a prediction first:** you train each model on 4 to 64 pairs. At how many pairs will the linear-attention model fall to half of its queries right? And softmax?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mqar_batch`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return a `utils.RecallBatch(keys, values, answers)` of `batch` sequences, each with `n_pairs` pairs followed by `n_pairs` queries.
Draw `n_pairs` **distinct** keys from `range(utils.N_KEYS)` for each sequence and a random value from `range(utils.N_VALUES)` for each. The first `n_pairs` positions show (key, value).
The next `n_pairs` positions show a stored key in a random order (each stored key once), with the value `utils.N_VALUES` (a "?" mark). `answers` is -100 at the first `n_pairs` positions, and at a query position the value written under that key.
Use `torch.Generator().manual_seed(seed)` so the same seed gives the same batch.

Distinct keys matter: with a repeated key the right answer would be ambiguous (which write do we want?), which is Part 4's overwrite question, not this one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mqar_batch(batch: int, n_pairs: int, seed: int = 0) -> utils.RecallBatch:
    """Multi-query associative recall: write n_pairs (key, value) pairs, then query every stored key once."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    gen = t.Generator().manual_seed(seed)
    keys = t.rand(batch, utils.N_KEYS, generator=gen).argsort(-1)[:, :n_pairs]
    values = t.randint(0, utils.N_VALUES, (batch, n_pairs), generator=gen)
    order = t.rand(batch, n_pairs, generator=gen).argsort(-1)
    query_keys, answers = keys.gather(1, order), values.gather(1, order)
    return utils.RecallBatch(
        keys=t.cat([keys, query_keys], dim=1),
        values=t.cat([values, t.full_like(query_keys, utils.N_VALUES)], dim=1),
        answers=t.cat([t.full_like(keys, -100), answers], dim=1),
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mqar_batch(mqar_batch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

To draw distinct keys, sort a row of random numbers of length `N_KEYS` and keep the first `n_pairs` indices. To query in a random order, `gather` the keys and values with the same random permutation.
</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_mqar_batch passed!`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `linear_attention_torch`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Part 1's kernel attention, in PyTorch and batched, so that a model can train through it. Given `q, k, v` of shape `(batch, seq, d)`, use the feature map $\phi(x)=\mathrm{elu}(x)+1$ and return `(out, state)`:
`out` is the causal, normalized kernel attention (shape `(batch, seq, d)`), and `state` is the memory after the last token, $\sum_s \phi(k_s)\,v_s^\top$, of shape `(batch, d, d)`. The state's shape doesn't depend on `seq`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def linear_attention_torch(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Causal normalized linear attention with the elu+1 feature map, and the final d x d memory."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    phi_q, phi_k = F.elu(q) + 1, F.elu(k) + 1
    weights = (phi_q @ phi_k.transpose(-1, -2)).tril()
    out = (weights @ v) / weights.sum(-1, keepdim=True)
    state = phi_k.transpose(-1, -2) @ v
    return out, state
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_linear_attention_torch(linear_attention_torch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Build the `(seq, seq)` matrix of $\phi(q_t)\cdot\phi(k_s)$, zero everything above the diagonal with `tril`, and divide each row by its sum. The final state needs no mask: it is $\phi(K)^\top V$.
</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_linear_attention_torch passed!`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `recall_vs_pairs`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`models` maps a name to a list of trained models (one per seed).
For each model and each `n_pairs` in `pairs`, generate a fresh batch with `mqar_batch(256, n_pairs, seed=10_000 + n_pairs)` (the same batch for every model), run the model on `(batch.keys, batch.values)`, and return the fraction of **queries** it gets right.
Return a dictionary from name to an array of shape `(seeds, len(pairs))`.

With `shuffle_values=True`, first permute the values of the written pairs within each sequence (keep the answers as they were). That breaks the binding between a key and its value, so a model that really reads the memory should drop to chance.
Accuracy counts the query positions only: the write positions have no answer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def recall_vs_pairs(models: dict[str, list], pairs, shuffle_values: bool = False) -> dict[str, np.ndarray]:
    """Recall at the queries, for every model and every number of pairs, on the same fresh batches."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    results = {name: np.zeros((len(runs), len(pairs))) for name, runs in models.items()}
    for j, n_pairs in enumerate(pairs):
        batch = mqar_batch(256, n_pairs, seed=10_000 + n_pairs)
        values = batch.values
        if shuffle_values:
            values = values.clone()
            perm = t.rand(256, n_pairs, generator=t.Generator().manual_seed(1)).argsort(-1)
            values[:, :n_pairs] = values[:, :n_pairs].gather(1, perm)
        is_query = batch.answers != -100
        for name, runs in models.items():
            for i, model in enumerate(runs):
                with t.no_grad():
                    predictions = model(batch.keys, values).argmax(-1)
                results[name][i, j] = float((predictions[is_query] == batch.answers[is_query]).float().mean())
    return results
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_recall_vs_pairs(recall_vs_pairs, mqar_batch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`batch.answers != -100` is the mask of query positions. Index both the predictions and the answers with it before averaging.
</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_recall_vs_pairs passed!`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now train the three kinds of model, three seeds each (seeds 0, 1, 2), 2,000 steps with a random number of pairs from 4, 8, 16, 32 and 64 at every step. Then test each at 4 to 128 pairs: 128 is twice the largest number it trained on. The three models differ only in the mixer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MIXERS = {
    "softmax": utils.causal_softmax_mixer,
    "linear": lambda q, k, v: linear_attention_torch(q, k, v)[0],
    "retention": utils.retention_mixer,
}
D_MODEL, SEEDS, PAIRS = 32, (0, 1, 2), (4, 8, 16, 32, 64, 128)
recall_models = {}
for name, mixer in MIXERS.items():
    recall_models[name] = []
    for seed in tqdm(SEEDS, desc=name, leave=False):
        model = utils.TinyRecallLM(mixer, D_MODEL, seed)
        utils.train_recall_lm(model, mqar_batch, seed=seed)
        recall_models[name].append(model.eval())
recall = recall_vs_pairs(recall_models, PAIRS)
shuffled = recall_vs_pairs(recall_models, PAIRS, shuffle_values=True)
parameter_counts = {name: sum(p.numel() for p in runs[0].parameters()) for name, runs in recall_models.items()}
print("parameters:", parameter_counts)
print(f"{'pairs':<22}" + "".join(f"{p:>8}" for p in PAIRS))
for name, runs in recall.items():
    print(f"{name:<22}" + "".join(f"{x:>8.3f}" for x in runs.mean(0)))
print(f"{'shuffled values':<22}" + "".join(f"{x:>8.3f}" for x in np.concatenate(list(shuffled.values())).mean(0)))
print("seed range at 64 pairs:", {name: (round(float(r[:, 4].min()), 3), round(float(r[:, 4].max()), 3)) for name, r in recall.items()})
utils.plot_recall_vs_pairs(recall, PAIRS, {"shuffled values (all models)": np.concatenate(list(shuffled.values()))}, 1 / utils.N_VALUES, 64)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/recall_vs_pairs.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">parameters: {'softmax': 13488, 'linear': 13488, 'retention': 13488}
pairs                        4       8      16      32      64     128
softmax                  1.000   1.000   1.000   1.000   1.000   1.000
linear                   0.970   0.922   0.841   0.694   0.484   0.323
retention                1.000   0.990   0.938   0.767   0.523   0.329
shuffled values          0.276   0.181   0.130   0.095   0.082   0.074
seed range at 64 pairs: {'softmax': (1.0, 1.0), 'linear': (0.455, 0.524), 'retention': (0.518, 0.528)}</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

The grey vertical line marks 64 pairs, the most the models trained on. Softmax attention is right on every query at every number of pairs, including 128, twice what it trained on, with the same 13,488 parameters as the other two.
Linear attention and retention both fall as the pairs pass the memory's 32 dimensions: linear goes from 0.970 at 4 pairs to 0.694 at 32, 0.484 at 64 and 0.323 at 128; retention from 1.000 to 0.767, 0.523 and 0.329.
At 64 pairs, twice the memory's width, both are right on about half of the queries (seed ranges 0.455 to 0.524 for linear and 0.518 to 0.528 for retention), and at 128 they are indistinguishable.
The controls: guessing among 16 values gets 0.0625 (the dotted line). With the values shuffled among the pairs, all three models fall to 0.276 at 4 pairs and 0.074 at 128, so they were reading the stored values.
The shuffled control is above 0.0625 for few pairs, probably because a shuffle of four values often leaves a value in place or gives the same value; the anomaly hunt in the Bonus asks you to check.
Retention's decay makes little difference here: it is a little ahead of linear attention from 4 to 64 pairs and level at 128. We haven't tested why; the queries come after every write, so recency isn't what the task asks for.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- With a 32-dimensional memory, linear attention and retention answer 0.970 and 1.000 of the queries at 4 pairs, and fall to 0.484 and 0.523 at 64 pairs and about a third at 128. Softmax attention is at 1.000 throughout.
- Shuffling the values drops all three to 0.074 at 128 pairs and 0.276 at 4, and guessing gets 0.0625, so the models read what was stored.
- A fixed-size memory runs out when the keys outnumber its dimensions. Doubling the memory to 64 × 64 takes linear attention at 64 pairs from 0.484 to 0.796, and softmax pays for its perfect recall with a cache that grows with the sequence.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

**Make a prediction first:** a linear-attention model with a 64 × 64 memory instead of 32 × 32. At 64 pairs, will it be right on about half of its queries, or on more?

Change `TRY_D` and run. Then change only `TRY_PAIRS` to 128.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TRY_D, TRY_PAIRS = 64, 64
try_models = {"linear": [utils.TinyRecallLM(MIXERS["linear"], TRY_D, seed) for seed in SEEDS]}
for seed, model in zip(SEEDS, try_models["linear"]):
    utils.train_recall_lm(model, mqar_batch, seed=seed)
    model.eval()
try_recall = recall_vs_pairs(try_models, (TRY_PAIRS,))["linear"][:, 0]
print(f"linear, d = {TRY_D}, {TRY_PAIRS} pairs: recall {np.round(try_recall, 3).tolist()} (mean {try_recall.mean():.3f}); at d = 32 it was {recall['linear'][:, PAIRS.index(TRY_PAIRS)].mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">linear, d = 64, 64 pairs: recall [0.802, 0.796, 0.789] (mean 0.796); at d = 32 it was 0.484</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

Doubling the memory moves linear attention at 64 pairs from about half (0.484) to 0.796 on average, with all three seeds between 0.789 and 0.802. Change `TRY_PAIRS` to 128 and the recall should fall back towards half again.
</details>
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
You've built three memories, loaded a released RWKV and trained three tiny models on recall. We ran five more experiments, changing one thing each time, and we haven't shown you any of them. Before you see them, predict them.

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

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one. A ranking gives one point for every pair of runs you put in the right order. Write `=` when you think two runs land within 0.05 of each other.
The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The measures.** Questions 1 and 2 are about **accuracy on the twelve overwrite episodes** of Part 4 (a number from 0 to 1). Questions 3 and 4 are about **recall at the queries**, as in Part 5; "your run" means seed 0, and a number averaged over seeds says so (seeds 0, 1, 2).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A gentler decay &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** You ran retention with γ = 0.5 on the twelve overwrite episodes, and it answered 12 of 12.

**This question changes.** You decay more slowly.

```diff
- retention_parallel(qs, keys, values, 0.5)
+ retention_parallel(qs, keys, values, 0.9)
```

Retention's accuracy on the twelve episodes is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.5 | 0.5 to 0.75 | 0.75 to 0.99 | 0.99 or more |

## Q2. No decay at all &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**This question changes.** You switch the decay off, and keep the cohort and the first-index tie rule.

```diff
- retention_parallel(qs, keys, values, 0.5)
+ retention_parallel(qs, keys, values, 1.0)
```

Retention's accuracy on the twelve episodes is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.45 | 0.45 to 0.55 | 0.55 to 0.75 | 0.75 or more |

## Q3. A bigger memory &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** The linear-attention model with a 32 × 32 memory was right on about half of its queries at 64 pairs.

**This question changes.** You double the model's width, and with it the memory: 64 × 64, averaged over seeds 0, 1 and 2.

```diff
- model = utils.TinyRecallLM(mixer, 32, seed)
+ model = utils.TinyRecallLM(mixer, 64, seed)     # linear attention, tested at 64 pairs
```

Its recall at 64 pairs is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.65 | 0.65 to 0.75 | 0.75 to 0.9 | 0.9 or more |

## Q4. Twice as many pairs as you trained on &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The three models trained on up to 64 pairs, and the figure ran to 128 for the first time.

**This question changes.** You compare the three at 128 pairs, averaged over seeds 0, 1 and 2.

```diff
- recall_vs_pairs(recall_models, (4, 8, 16, 32, 64))
+ recall_vs_pairs(recall_models, (128,))   # A: softmax   B: linear   C: retention
```

**Rank A, B and C** by recall, lowest first, for example `A < B = C`. Use `=` for runs within 0.05 of each other.

## Q5. How far back does the last layer remember? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** You turned each RWKV channel's raw decay into the lag at which its weight on an old write falls below 1%, and plotted a histogram for every layer.

**This question changes.** You take the **median** of those lags over the 768 channels of the last layer (layer 11).

```diff
- np.median(horizons[0])
+ np.median(horizons[11])
```

The median horizon, in tokens, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 100 | 100 to 250 | 250 to 700 | 700 to 2,000 | 2,000 or more |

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
    "Q4": "",  # e.g. "A < B = C"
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
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=4),
        "Q4": Ranking("B = C < A"),
        "Q5": Interval("c", points=3),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a gentler decay</summary>

| run | accuracy on the twelve episodes |
| --- | --- |
| retention, γ = 0.9 | 1.000 (12 of 12) |

**Answer: e.** Retention with γ = 0.9 answers all twelve.

**The mental model.** Part 4's result: retention gets the newest red write right whenever it weights it above the old one, and any γ below 1 does: the new write has weight 1 and the old one γ² = 0.81, and the blue write has no overlap with a red query. The decay only has to be present, not strong.

If you chose d or lower, you expected a slow decay to let the old write compete.
</details>

<details>
<summary>Reveal - Q2: no decay at all</summary>

| run | accuracy on the twelve episodes |
| --- | --- |
| retention, γ = 1.0 | 0.500 (6 of 12) |
| kernel average (Part 4) | 0.500 |

**Answer: c.** With no decay, retention answers 6 of 12, the same as the kernel average.

**The mental model.** Without a decay the old and the new red write have equal weight, the readout is a tie between their values, and `argmax` picks the lower index: right when the new value sorts first, wrong when the old one does, which is half of the ordered pairs.
Part 4's try-it cell showed this tie for one episode.

If you chose d or e, you took retention itself to prefer recent writes; it's the decay that does.
</details>

<details>
<summary>Reveal - Q3: a bigger memory</summary>

| run | recall at 64 pairs, linear attention, d = 64, seeds 0, 1, 2 | mean |
| --- | --- | --- |
| d = 32 (your run's setting) | 0.455 to 0.524 | 0.484 |
| d = 64 | 0.802, 0.796, 0.789 | 0.796 |

**Answer: d.** Doubling the memory takes linear attention at 64 pairs from 0.484 to 0.796.

**The mental model.** The figure's linear curve fell as the pairs passed the memory's 32 dimensions: 0.694 at 32 pairs and 0.484 at 64. A 64 × 64 memory has twice the room, so 64 pairs now sits where 32 sat before, at 0.796 against 0.694.
Capacity grows roughly with d but not exactly in proportion; we haven't tried other sizes.

If you chose e, you expected the memory to hold up to d pairs perfectly, and the d = 32 curve (0.841 at 16 pairs) already said it doesn't. If you chose b or lower, you expected the size not to matter much.
</details>

<details>
<summary>Reveal - Q4: twice as many pairs as you trained on</summary>

| model | recall at 128 pairs, mean over seeds 0, 1, 2 |
| --- | --- |
| A: softmax | 1.000 |
| B: linear | 0.323 |
| C: retention | 0.329 |

**Answer: `B = C < A`.** B and C are 0.006 apart, well inside the tolerance of 0.05, and A is 0.67 above both.

**The mental model.** The figure: softmax stays at 1.000 as the pairs grow, and the fixed-size memories fall. At 128 pairs, four times the memory's width, both are at about a third. Retention was ahead of linear attention at 64 pairs (0.523 against 0.484), but by 128 that is gone.

If you wrote `B < C`, you extended the 64-pair gap. If you put softmax level with the others, you expected it to run out of room too, which it doesn't at this size: it keeps every key and value.
</details>

<details>
<summary>Reveal - Q5: how far back does the last layer remember?</summary>

| layer | median horizon (tokens) |
| --- | --- |
| 0 | 3.0 |
| 6 | 252.0 |
| 11 | 470.0 |

**Answer: c.** The median channel of layer 11 forgets a write (to 1%) after 470 tokens.

**The mental model.** Part 3's histograms: the channels' horizons move to longer lags with depth, from a median of 3 in layer 0 to about 500 from layer 7 on. The median is not the longest channel (2,313 tokens in layer 11), and only 11 of its 768 channels pass 1,000.

If you chose a or b, you expected the short memories of the early layers to continue. If you chose d or e, you took the few long channels for typical ones.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **Decay is what makes a memory prefer the recent** (Q1, Q2): with any γ below 1 retention answers all twelve overwrites, and with γ = 1 it ties, as the kernel average does (0.500).
- **A fixed-size memory runs out in proportion to its size** (Q3, Q4): a 64 × 64 memory holds more pairs than a 32 × 32 one (0.796 against 0.484 at 64 pairs), and at 128 pairs both linear attention and retention are at about a third while softmax is perfect.
- **Memory horizons grow with depth in RWKV-4 169M** (Q5): the median channel of the last layer forgets after 470 tokens, against 3 in the first.

## Try it yourself - reproduce one result

Seeds matter in this lesson, and three is not many. Train the softmax and linear models again with seeds 3, 4 and 5 and compare their recall at 64 pairs with Part 5's.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

extra = {name: [utils.TinyRecallLM(MIXERS[name], D_MODEL, seed) for seed in (3, 4, 5)] for name in ("softmax", "linear")}
for name, runs in extra.items():
    for seed, model in zip((3, 4, 5), runs):
        utils.train_recall_lm(model, mqar_batch, seed=seed)
        model.eval()
extra_recall = recall_vs_pairs(extra, (64,))
for name, runs in extra_recall.items():
    print(f"{name:<10} 64 pairs, seeds 3 to 5: {np.round(runs[:, 0], 3).tolist()}  mean {runs[:, 0].mean():.3f}   (seeds 0 to 2: {recall[name][:, PAIRS.index(64)].mean():.3f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">softmax    64 pairs, seeds 3 to 5: [1.0, 1.0, 1.0]  mean 1.000   (seeds 0 to 2: 1.000)
linear     64 pairs, seeds 3 to 5: [0.468, 0.53, 0.521]  mean 0.506   (seeds 0 to 2: 0.484)</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

Softmax is at 1.000 again. Linear attention on seeds 3 to 5 is at 0.468 to 0.530 (mean 0.506), against 0.455 to 0.524 (mean 0.484) on seeds 0 to 2.
Six seeds put it at about half at 64 pairs, but whether the mean lands just under or just over 0.5 depends on the seeds: don't read much into the exact crossing point.
</details>

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reuses the models of Part 5 and trains the three 64-wide linear models of Q3 (about 20 seconds). You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the answers written in the key above are still the ones these runs produce.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e a value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


def overwrite_accuracy(gamma: float) -> float:
    """Retention's accuracy on the twelve overwrite episodes of Part 4."""
    episodes = last_write_episodes()
    scores = [retention_parallel(np.repeat(e["query"][None, :], 3, axis=0), e["keys"], e["values"], gamma)[-1] for e in episodes]
    return recall_accuracy(np.array(scores), np.array([e["answer"] for e in episodes]))


q1, q2 = overwrite_accuracy(0.9), overwrite_accuracy(1.0)
q3_models = {"linear": [utils.TinyRecallLM(MIXERS["linear"], 64, seed) for seed in SEEDS]}
for seed, model in zip(SEEDS, q3_models["linear"]):
    utils.train_recall_lm(model, mqar_batch, seed=seed)
    model.eval()
q3_runs = recall_vs_pairs(q3_models, (64,))["linear"][:, 0]
q3 = float(q3_runs.mean())
q4 = {letter_: float(recall[name][:, PAIRS.index(128)].mean()) for letter_, name in zip("ABC", ("softmax", "linear", "retention"))}
q5 = float(np.median(horizons[11]))

print(f"Q1: retention, gamma 0.9, twelve episodes: {q1:.3f}")
print(f"Q2: retention, gamma 1.0, twelve episodes: {q2:.3f}   (kernel average: 0.500)")
print(f"Q3: linear, d = 64, 64 pairs, seeds 0 to 2: {np.round(q3_runs, 3).tolist()}  mean {q3:.3f}")
print("Q4: 128 pairs, mean over 3 seeds: " + ", ".join(f"{k} {v:.3f}" for k, v in q4.items()))
print(f"Q5: RWKV-4 169M, layer 11, median horizon: {q5:.0f} tokens")
utils.plot_quiz_runs(
    {"Q1\nγ 0.9": q1, "Q2\nγ 1.0": q2, "Q3\nlinear d=64\n64 pairs": q3, "Q4 A\nsoftmax\n128 pairs": q4["A"], "Q4 B\nlinear": q4["B"], "Q4 C\nretention": q4["C"]},
    "Accuracy in the quiz runs (Q5 is a number of tokens: see above)", "accuracy or recall", {"guessing among 16 values": 1 / utils.N_VALUES},
)

# the written key must still be what these runs produce
assert letter(q1, [0.25, 0.5, 0.75, 0.99]) == quiz.questions["Q1"].key, "Q1 key has drifted"
assert letter(q2, [0.25, 0.45, 0.55, 0.75]) == quiz.questions["Q2"].key, "Q2 key has drifted"
assert letter(q3, [0.5, 0.65, 0.75, 0.9]) == quiz.questions["Q3"].key, "Q3 key has drifted"
ranking = Ranking.from_values(q4, eps=0.05)
assert ranking.grade(quiz.questions["Q4"].key_text)[0] == ranking.out_of, "Q4 key has drifted"
assert letter(q5, [100, 250, 700, 2000]) == quiz.questions["Q5"].key, "Q5 key has drifted"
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: retention, gamma 0.9, twelve episodes: 1.000
Q2: retention, gamma 1.0, twelve episodes: 0.500   (kernel average: 0.500)
Q3: linear, d = 64, 64 pairs, seeds 0 to 2: [0.802, 0.796, 0.789]  mean 0.796
Q4: 128 pairs, mean over 3 seeds: A 1.000, B 0.323, C 0.329
Q5: RWKV-4 169M, layer 11, median horizon: 470 tokens
The written key matches these runs.</pre>
</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each bar is one quiz run. Q1 and Q2 are accuracy on the twelve overwrite episodes: 1.000 with γ = 0.9 and 0.500 with γ = 1.0. Q3 is linear attention with a 64-dimensional memory at 64 pairs (0.796).
The three bars for Q4 are the models at 128 pairs: softmax at 1.000, linear attention and retention at 0.323 and 0.329, against the dotted line of guessing (0.0625). Q5 is a number of tokens (470) and isn't in the figure.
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
## What this lesson doesn't show

- **Every number is tiny.** The recall models have one layer, 32 dimensions and about 13,000 parameters, and train for 2,000 steps.
  The pair count at which linear attention gives out is a property of that size and of how it was trained, not a constant of the method. Q3 showed that the memory size moves it.
- **One layer, one head, one decay.** Retention here has a single γ = 0.99 and no rotation; the real RetNet has several heads with different decays and a gated stack. RWKV's per-channel decays, which Part 3 reads, are exactly what this retention model lacks.
- **Recall is one task.** A fixed-size memory can be a good fit for other tasks (the state-tracking of 5.5) and a poor one for recall. Nothing here ranks the architectures as language models.
- **The RWKV check covers four blocks of the released model.** We compared blocks 1 to 4 on a 16-token prompt, not the embedding, the first block's extra layer norm, the later blocks' rescaling, the output head or generation.
- **A horizon is a threshold on a coefficient, not a context length.** A large key can make an old write matter long after its weight has fallen below 1%.

## Anomaly hunt

Why is the shuffled-value control above chance (1/16) at 4 pairs, and why does it come down as the pairs go up? Work out what a model that reads the memory perfectly scores when the values are permuted among 4 pairs, then among 64.
Then change the **task**, not the seed: ask for the *first* value written under a key that is written twice. Predict which of the three models is hurt, before you run it.

**Open questions.** Does linear attention with a larger feature map (more dimensions after the map, as in Based) hold more pairs at the same parameter count? Where does the recall of the real RWKV-4 169M give out on this task, with the pairs written as text?

## Further reading

- [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236): positive-kernel normalization and recurrent states.
- [Retentive Network](https://arxiv.org/abs/2307.08621): retention, multi-scale heads and three computation schedules.
- [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048): token shift, WKV and channel mixing.
- [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927): the multi-query associative recall task.
- [Simple linear attention language models balance the recall-throughput tradeoff](https://arxiv.org/abs/2402.18668) (Based): recall against state size.
- [RWKV-LM](https://github.com/BlinkDL/RWKV-LM): the official implementation.
'''

