# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A memory instead of an attention matrix", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Retention in three forms", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Inside an RWKV-4 block", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "What does the memory remember?", "icon": "4-circle-fill", "subtitle": "(5%)"},
    {"title": "Where does a fixed-size memory run out?", "icon": "5-circle-fill", "subtitle": "(20%)"},
    {"title": "Replace one fact, keep the rest", "icon": "6-circle-fill", "subtitle": "(20%)"},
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
Now try a different challenge. Write a value under each of 64 **distinct** keys and ask for them all in a new order. Can a single fixed-size matrix keep the values separate, or will some queries pick up pieces of other answers?

We'll start with NumPy examples you can work through by hand. In Part 3 we'll also open a released RWKV-4 checkpoint. In Part 5 we'll train three tiny PyTorch models on 4 to 64 pairs and test them on up to 128, and in Part 6 five more on facts that change. Everything runs on a CPU.

In this section you will:

- write causal kernel attention as a fixed-size memory and inspect a read after an overwrite
- compute retention three ways and check that they agree
- build an RWKV-4 block, load the released 169M weights and compare it with `transformers`
- measure how quickly the weights on old writes decay in each RWKV channel
- train softmax, linear and retention models at the same width and plot recall against the number of pairs, with shuffled values as a control
- build a memory that looks before it writes, and test which memories can replace one fact and keep the others
- open up a trained two-layer model and find out what it writes when a fact changes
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

You'll build the pieces of an RWKV-4 block (token shift, the stable weighted average, channel mixing), load the released 169M weights and measure how quickly each channel discounts an old write.

> ##### Learning Objectives
>
> - Implement the token shift, the numerically stable WKV operator and channel mixing, and compose them into a block
> - Map the released checkpoint's parameters onto your block, and check it against `transformers`
> - Turn RWKV's raw decay parameter into a memory horizon, and compare layers

### 4️⃣ What does the memory remember?

You'll go back to the overwrite puzzle, and compare three readouts on twelve exact episodes.

> ##### Learning Objectives
>
> - Compare kernel attention, retention and softmax on the same overwrites
> - Explain why the readouts that tie or leak give the answers they do

### 5️⃣ Where does a fixed-size memory run out?

You'll train softmax, linear and retention models of the same size and compare the fraction of correct answers as you add more distinct key-value pairs.

> ##### Learning Objectives
>
> - Generate multi-query associative recall, and measure recall at the queries only
> - Implement linear attention in PyTorch and check its state is d × d
> - Compare three mixers against chance and a shuffled-value control

### 6️⃣ Replace one fact, keep the rest

You'll build a memory that looks at what it holds before it writes, and race it against a sum and a well-chosen decay. Then five trained models try the same task, and you'll test an explanation of how one of them does it.

> ##### Learning Objectives
>
> - Implement the delta rule, one write at a time and for a whole sequence at once
> - Measure replaced and untouched facts apart, against a fairly tuned opponent
> - Work out how fast each memory loses a fact that nobody touched
> - Transplant a single write between two runs, to tell two explanations apart

### 🎯 Held-out Quiz

Five questions about decay, width, the step of a write and memory horizons. Use the measurements you've made to explain your predictions.

> ##### Learning Objectives
>
> - Predict how decay, memory size and the step size change recall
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

Everything runs on a CPU. The first four parts take seconds. Part 3 downloads the released RWKV-4 169M checkpoint (about 0.7 GB, once), Part 5 trains nine tiny models, and Part 6 trains 25.
A full run of the notebook, quiz runs included, took 9 minutes on the CPU of a 24-core Intel Core Ultra 9 285HX laptop that was busy with other work, with the checkpoint already downloaded. More than half of that is one training cell in Part 6.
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

Start with one-hot red and blue keys. After a single write of A under red, which row of the numerator state changes? Track that row and the corresponding denominator entry as you add the next two writes.
We'll use float64. Even at this precision, two ways of grouping the same sums can give slightly different answers.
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

For a very slow decay, $d$ can round to 1, giving an infinite horizon. Avoid that rounding step by working directly with the log decay.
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

Compare the median horizons. They grow from 3 tokens in layer 0 to 23.5 in layer 3 and 252 in layer 6. The late layers have much longer typical horizons, although the median can fall from one layer to the next.
Now look at the extremes. Layer 0 has a channel whose weight takes almost 22 million tokens to fall to 1%. A slow decay on its own tells us little about the value stored there or whether the model uses it.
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

After 23 tokens, 612 of the 768 channels of layer 11 still put more than 1% of their read on the first token. Compare that share with the horizon. One is a fraction of this particular read and the other measures how quickly an isolated write decays.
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
- The checkpoint's raw decay parameter is $w$ with $d=\exp(-\exp(w))$. Computing horizons from $w$ directly avoids losing the decay rate when $d$ itself rounds to 1.
- The median channel's weight reaches 1% much later in the final layers than in layer 0. The very longest horizon in the printed rows belongs to layer 0.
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

Compare three readouts on the same writes and query: undamped normalized kernel attention, retention with gamma
0.5 and softmax content attention with temperature 0.1. Decode by `argmax`, with NumPy's first-index tie rule.
We care about both the token and the underlying coefficients: an answer can be correct because of a tie rule.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def last_write_episodes(n_values=4):
    """All pairs of an old and a different new red value, with a blue write in between."""
    episodes = []
    for old in range(n_values):
        for new in range(n_values):
            if old != new:
                episodes.append(dict(
                    keys=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),  # red, blue, red
                    values=np.eye(n_values)[[old, (old + 1) % n_values, new]],
                    query=np.array([1.0, 0.0]),
                    answer=new,
                ))
    return episodes

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Twelve overwrite queries

**Make a prediction first:** both red writes have the same key. Will softmax and the kernel average choose the same letter in all twelve episodes?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

episodes = last_write_episodes()
names = ["kernel average", "retention γ=.5", "softmax content"]
all_scores, rows = {name: [] for name in names}, []
for e in episodes:
    qs, k, v = np.repeat(e["query"][None, :], 3, axis=0), e["keys"], e["values"]
    scores = [kernel_attention_parallel(qs, k, v)[-1], retention_parallel(qs, k, v, 0.5)[-1], causal_softmax_attention(qs, k, v, 0.1)[-1]]
    rows.append({"old": "ABCD"[v[0].argmax()], "new/target": "ABCD"[e["answer"]], **{name: "ABCD"[score.argmax()] for name, score in zip(names, scores)}})
    for name, score in zip(names, scores):
        all_scores[name].append(score)
answers = np.array([e["answer"] for e in episodes])
accuracies = [float((np.array(all_scores[name]).argmax(-1) == answers).mean()) for name in names]
display(pd.DataFrame(rows))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(names, accuracies)
axes[0].set(ylim=(0, 1.05), ylabel="correct / 12 episodes", title="Is the latest red value read?")
matrix = np.array([all_scores[name][0] for name in names])
im = axes[1].imshow(matrix, aspect="auto", cmap="viridis")
axes[1].set(xticks=range(4), xticklabels=list("ABCD"), yticks=range(3), yticklabels=names, xlabel="answer value", title="Episode 0 (red → A, blue → B, red → B): coefficients")
fig.colorbar(im, ax=axes[1], label="readout coefficient")
fig.tight_layout()
plt.show()
print(dict(zip(names, accuracies)))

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
Why does softmax get three more answers right than the kernel average? Look closely at the two largest entries of `all_scores["softmax content"][0]`.

<details>
<summary>Answer</summary>

In episode 0 we write A, B, B. The two red writes get identical scores. But blue gets a small positive weight too, and its value is also B. The read is approximately `[0.49998865, 0.50001135, 0, 0]`. The difference is too small to see on the heatmap, but it changes the winning letter from A to B.
This happens for A → B, B → C and C → D. The distractor also agrees with the new value for D → A, but the first-index tie rule already gave A the win there. Softmax gains three correct answers without using the order of the red writes.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now compare the two ways a memory can go wrong. When you write twice under the same key, you need a rule for picking one write. Even when every key is distinct, a query can pick up contributions from other keys. Part 5 asks how often trained models get that second task right.

## Summary of 4️⃣

- On the twelve overwrite episodes the kernel average gets 6 right, retention (γ = 0.5) 12 and softmax content attention 9.
- Decay gives the newer red write more weight. Softmax gives the two red writes equal weight, but blue sometimes tips the balance.
- We only asked for red. What a decay does to blue, and to many other facts, is the question of Part 6.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

**Make a prediction first:** retention with γ = 1 forgets nothing. On the first episode (red → A, blue → B, red → B), what will it return for a query of red?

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

A linear-attention memory stores a $d\times d$ matrix $S$. Each write adds $\phi(k)\,v^\top$. For a query $q$, the numerator is $\phi(q)^\top S$. The normalised read divides by the sum of the query's weights on the keys.
Imagine two orthogonal unit key features $e_1,e_2$ and a query matching $e_1$. You get $v_1$. Add a third key feature $(1,1)/\sqrt{2}$ and the numerator becomes $v_1 + v_3/\sqrt{2}$. The denominator becomes $1 + 1/\sqrt{2}$.
At most $d$ key features can be mutually orthogonal. That's an illustration of interference. In our model $\mathrm{ELU}(x)+1$ gives positive entries, so even two keys can interfere. Softmax attention keeps a separate key and value for each position and pays for a growing cache.

The task is multi-query associative recall (the recall task of the Zoology and Based papers). A sequence writes $P$ pairs, each with a distinct key (one of 256) and a value (one of 16), and then asks for the value of every stored key, in a random order.
Each position shows one pair, or just a key and a "?" at a query.
The model is one residual block around a mixer (softmax attention, linear attention or retention), with 32-dimensional states, about 13,000 parameters for each of the three. With 16 values, guessing gets 1/16 = 0.0625.

**Make a prediction first:** when you go from 4 to 64 pairs, will linear attention and softmax both stay above 90% recall, will one drop to about half, or will both struggle?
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

Distinct keys matter: with a repeated key the right answer would be ambiguous (which write do we want?), which is the overwrite question of Parts 4 and 6, not this one.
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
Here `Tensor` means `t.Tensor`. If your Python evaluates annotations immediately, run `from torch import Tensor` first.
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

With `shuffle_values=True`, first permute the values of the written pairs within each sequence (keep the answers as they were). Even a perfect reader can still be right if a value stays put or the new value happens to be the same. How should the number of pairs affect that control?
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
We'll train one model per mixer for each of seeds 0, 1 and 2. Each model takes 1,500 steps, drawing a pair count from 4, 8, 16, 32 and 64 at each step. The three models differ only in the mixer. We'll also test at 128 pairs, twice the largest training count.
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
At 64 pairs, twice the memory's width, both are right on about half the queries (seed ranges 0.455 to 0.524 for linear and 0.518 to 0.528 for retention). Retention is a little ahead from 4 to 64 pairs. At 128 their means differ by just 0.006.
Guessing uniformly among 16 values gives 0.0625 (the dotted line). The shuffled curve averages **all three mixers and all three seeds**. It falls from 0.276 at 4 pairs to 0.074 at 128. Why might a perfect reader also score above the dotted line? The Bonus asks you to work that out.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- At model width 32, linear attention and retention answer 0.970 and 1.000 of the queries at 4 pairs, and fall to 0.484 and 0.523 at 64 pairs and about a third at 128. Softmax attention is at 1.000 throughout.
- Shuffling the values gives a mean across models and seeds of 0.276 at 4 pairs and 0.074 at 128. The gap from intact recall shows how much this task depends on the bindings.
- Recall falls gradually as we add pairs to the fixed-size memory. Softmax keeps perfect recall here with a cache that grows with the sequence. Next you'll test what a smaller memory costs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

**Make a prediction first:** a linear-attention model with a 16 × 16 memory instead of 32 × 32, so a quarter of the numbers. At 64 pairs the larger one was right on about half of its queries. Will the smaller one keep a quarter of that, half of it, or more?

Run the cell. Then change only `TRY_PAIRS`, to 16 or 128.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TRY_D, TRY_PAIRS = 16, 64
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">linear, d = 16, 64 pairs: recall [0.291, 0.294, 0.315] (mean 0.300); at d = 32 it was 0.484</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

At 64 pairs the smaller memory is right on 0.300 of the queries, against 0.484 with the larger one. A quarter of the numbers keeps more than half of the recall. The width also changes the embeddings and projections, so the smaller model has fewer parameters, too.
How could you vary the size of the memory while holding the number of learned parameters fixed?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 6️⃣ Replace one fact, keep the rest
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In Part 4 you overwrote red, and a decay gave the right answer every time. But we never asked for blue. In Part 5 every key was written only once. Now we want both at the same time: `red → C` should replace A, and everything else should stay.

A decay can't tell red from blue. It shrinks the whole memory at every write. Here is another idea: **before you write, look at what the memory already says for this key, and write only the difference.**
$$S \leftarrow S + \eta\; k\,\big(v - k^\top S\big)^\top$$

$k^\top S$ is what the memory says for the key $k$ now, and $v$ is what it should say. The keys have length 1, and $\eta$ is the step size. With $\eta = 1$, reading $k$ right after the write gives exactly $v$.
This is the **delta rule**, from 1960. Take away the term $k^\top S$ and you have the plain sum of Part 1. That one term is the subject of this part.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `delta_memory`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

`keys` has shape `(writes, d)`, and every key has length 1. `values` has shape `(writes, n_values)`. Start with an empty memory, go through the writes in order and apply the delta rule to each. Return the final memory `S` of shape `(d, n_values)`, as in Part 1.
Don't change the inputs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def delta_memory(keys, values, step=1.0):
    """Write every (key, value) pair with the delta rule and return the memory, shape (key, value)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    S = np.zeros((keys.shape[1], values.shape[1]))
    for k, v in zip(keys, values):
        S = S + step * np.outer(k, v - k @ S)
    return S
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_delta_memory(delta_memory)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What does the memory say for `k` before this write? It's one vector-matrix product, the same one you'd use to read it.
</details>

<details>
<summary>Help - my first write is right, but the third one isn't</summary>

Do you read the memory as it is now, or as it was at the start? Every write has to look at the newest memory.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Red, blue, red again

We write red → A, blue → B, red → C into three memories: the plain sum, retention with γ = 0.5 and the delta rule. In Part 4 the keys for red and blue had nothing in common. Here they overlap a little, as keys in a real model do: red is (1, 0) and blue is (0.6, 0.8), so red · blue = 0.6.

**Make a prediction first:** we ask every memory for red **and** for blue. Which of the three gets both right?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def sum_memory(keys, values):
    return keys.T @ values


def decay_memory(gamma):
    """Retention's final state for one decay, as a function of the writes."""
    return lambda keys, values: retention_recurrent(keys, keys, values, gamma)[1]


overlap = 0.6  # red . blue
red, blue = np.array([1.0, 0.0]), np.array([overlap, np.sqrt(1 - overlap**2)])
keys, values = np.array([red, blue, red]), np.eye(3)  # red -> A, blue -> B, red -> C
rows = []
for name, write in {"sum": sum_memory, "retention, γ = 0.5": decay_memory(0.5), "delta rule": delta_memory}.items():
    S = write(keys, values)
    for colour, key, right in (("red", red, "C"), ("blue", blue, "B")):
        read = np.round(key @ S, 6)
        best = [letter for letter, x in zip("ABC", read) if x == read.max()]
        rows.append({"memory": name, "asked for": colour, "A": read[0], "B": read[1], "C": read[2], "answer": " or ".join(best), "right answer": right})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">            memory asked for     A    B    C answer right answer
               sum       red  1.00 0.60 1.00 A or C            C
               sum      blue  0.60 1.00 0.60      B            B
retention, γ = 0.5       red  0.25 0.30 1.00      C            C
retention, γ = 0.5      blue  0.15 0.50 0.60      C            B
        delta rule       red  0.00 0.00 1.00      C            C
        delta rule      blue -0.38 0.64 0.60      B            B</pre>
</details>

Only one memory gets both. But look at its answer for blue: 0.64 for B and 0.60 for C. That's close. Nobody ever wrote C under blue, so where does it come from?

<details>
<summary>Answer</summary>

From the overlap. The last write adds something along the red key, and blue shares 0.6 of that direction. So 0.6 of the new C shows up when you read blue. The delta rule makes the read under **its own** key exact, and disturbs every other key as much as the two overlap.

Retention has the same leak and also halves blue's own B. Now the leak is larger than what's left of B, and blue answers C. The sum loses nothing, but it can't choose between A and C for red.
</details>

**Try it yourself.** Change `overlap` in the cell above. From which overlap on does the delta memory answer C for blue? Find it by trying, then on paper.

<details>
<summary>Answer</summary>

With overlap $o$, the delta memory reads blue as $1-o^2$ for B and $o$ for C. The two are equal at $o = (\sqrt{5}-1)/2 \approx 0.618$, the golden ratio. Our 0.6 was close to the edge.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `replace_and_keep`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Three writes are an example, not a measurement. `utils.fact_stream(n_facts, d, seed)` makes a longer list: `n_facts` random keys of length 1, each with one of 16 values. Half of the facts are written a second time with another value, at a random later place. A stream has these fields:

- `keys` `(writes, d)` and `values` `(writes, 16)`: all writes, in order
- `fact_keys` `(n_facts, d)`: the key of each fact
- `latest` `(n_facts,)`: the value written last under each key. That's the right answer.
- `updated` `(n_facts,)`: `True` for the facts that were written twice

`write` is a function from `(keys, values)` to a memory `S`, such as `delta_memory`. For every stream, build the memory, ask for **all** facts, and take the value with the largest read.
Return two numbers over all streams together: the share of right answers for the replaced facts, and the share for the untouched ones. One number would hide what we want to see.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def replace_and_keep(write, streams):
    """Return (accuracy on the replaced facts, accuracy on the untouched facts)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    right, updated = [], []
    for stream in streams:
        S = write(stream.keys, stream.values)
        right.append((stream.fact_keys @ S).argmax(-1) == stream.latest)
        updated.append(stream.updated)
    right, updated = np.concatenate(right), np.concatenate(updated)
    return float(right[updated].mean()), float(right[~updated].mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_replace_and_keep(replace_and_keep)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

One matrix product reads all facts of a stream at once. Collect the right/wrong flags of all streams first, and average at the end.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A fair race

A decay has a knob, and a badly chosen decay is an easy opponent. So for every number of facts we try twelve decays on **other** streams and keep the one whose smaller score is best. The delta rule gets no tuning: its step stays at 1. All memories have 64 × 16 numbers.

**Make a prediction first:** at 32 facts, how many of the replaced facts does each memory get right? And which memory keeps the untouched facts best at 128 facts, twice as many as the keys have dimensions?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

D_KEY, N_FACTS = 64, (8, 16, 32, 64, 128)
GAMMAS = 1 - np.logspace(-2.6, -0.5, 12)


def best_decay(n_facts):
    """The decay whose smaller score is best, chosen on streams that aren't used again."""
    tuning = [utils.fact_stream(n_facts, D_KEY, seed=50_000 + i) for i in range(30)]
    return max(GAMMAS, key=lambda gamma: min(replace_and_keep(decay_memory(gamma), tuning)))


race = {name: np.zeros((3, len(N_FACTS), 2)) for name in ("sum", "decay (tuned)", "delta rule")}
chosen = {n: best_decay(n) for n in N_FACTS}
for block in range(3):  # three separate sets of 40 streams
    for j, n in enumerate(N_FACTS):
        streams = [utils.fact_stream(n, D_KEY, seed=1000 * block + i) for i in range(40)]
        for name, write in {"sum": sum_memory, "decay (tuned)": decay_memory(chosen[n]), "delta rule": delta_memory}.items():
            race[name][block, j] = replace_and_keep(write, streams)

print("chosen decays:", {n: round(float(gamma), 3) for n, gamma in chosen.items()})
print(f"{'replaced / untouched':<22}" + "".join(f"{str(n) + ' facts':>14}" for n in N_FACTS))
for name, runs in race.items():
    print(f"{name:<22}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in runs.mean(0)))
utils.plot_replace_and_keep(race, N_FACTS, "One memory of 64 x 16 numbers, half of the facts written twice", "facts in the memory")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/replace_and_keep.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">chosen decays: {8: 0.915, 16: 0.946, 32: 0.965, 64: 0.985, 128: 0.994}
replaced / untouched         8 facts      16 facts      32 facts      64 facts     128 facts
sum                      0.51 / 1.00   0.49 / 1.00   0.48 / 0.99   0.49 / 0.91   0.45 / 0.71
decay (tuned)            0.93 / 1.00   0.88 / 0.96   0.84 / 0.84   0.75 / 0.77   0.62 / 0.64
delta rule               1.00 / 1.00   1.00 / 1.00   0.98 / 0.96   0.86 / 0.77   0.59 / 0.45</pre>
</details>

Each of the three is bad at something. What is it, and why?

<details>
<summary>Answer</summary>

- **The sum can't replace.** It reads the new value half of the time, at every size up to 64. That isn't really a measurement: A and C lie in the matrix with the same weight, whatever the keys are, so it has to be a coin toss. But the sum is the best at keeping: 0.91 of the untouched facts at 64 facts, and 0.71 at 128.
- **The decay has to compromise.** A fast one replaces well and loses the rest. A slow one keeps the rest and mixes up old and new. The best compromise gets 0.84 on both sides at 32 facts.
- **The delta rule does both, as long as there is room:** 0.98 and 0.96 at 32 facts. At 64 facts it keeps 0.77 of the untouched facts, the same as the decay and far behind the sum. At 128 it keeps 0.45, the least of the three.

So the delta rule loses facts that nobody replaced. Why? That's the next exercise.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how long does an untouched fact last? (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The delta rule never fades anything on purpose. Still, it loses untouched facts that the sum keeps. Work out why, with step 1:

1. A fact was written under the key $k$ and reads with strength 1. Now something else is written under another key $k'$. What is the strength of the first fact afterwards? (Only follow the first fact: set the new value to zero.)
2. For random keys of length 1 in $d$ dimensions, $(k\cdot k')^2$ is $1/d$ on average. What is left after $m$ more writes?
3. What is left in the plain sum after $m$ more writes? And with a decay γ?
4. Which facts does the delta memory lose first?

<details>
<summary>Hint</summary>

The write changes the memory by $k'(0 - k'^\top S)^\top$. Read that change with $k$: how much of $k'$ does $k$ see, and how much of the first fact did $k'$ see?
</details>

<details>
<summary>Answer</summary>

1. The strength goes from 1 to $1-(k\cdot k')^2$. The overlap counts twice: once when $k'$ reads the old fact, once when $k$ reads the correction.
2. About $(1-1/d)^m \approx e^{-m/d}$. After $d$ writes a bit more than a third is left.
3. In the sum, all of it, always. With a decay, $\gamma^m$.
4. The oldest. So the delta memory forgets, too, but its clock is set by $d$ and not by a knob, and it forgets only what overlaps with the new key. The fact under the same key has $k\cdot k'=1$ and goes completely. That's the overwrite.
</details>

The next cell checks 2 and 4.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rng = np.random.default_rng(0)
print("what is left of one fact after m more writes (d = 64)")
for m in (16, 64, 128):
    left = []
    for _ in range(100):
        keys = rng.normal(size=(m + 1, D_KEY))
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        values = np.zeros((m + 1, 1))
        values[0] = 1  # only the first write says something
        left.append((keys[0] @ delta_memory(keys, values)).item())
    print(f"  m = {m:>3}: measured {np.mean(left):.2f}, (1 - 1/d)^m = {(1 - 1 / D_KEY) ** m:.2f}")

streams = [utils.fact_stream(64, D_KEY, seed=90_000 + i) for i in range(200)]
print("untouched facts at 64 facts, right answers by the number of writes since")
print(f"{'':<16}{'0 to 31':>10}{'32 to 63':>10}{'64 to 95':>10}")
for name, write in {"sum": sum_memory, "decay (tuned)": decay_memory(chosen[64]), "delta rule": delta_memory}.items():
    hits, ages = [], []
    for stream in streams:
        right = (stream.fact_keys @ write(stream.keys, stream.values)).argmax(-1) == stream.latest
        hits.append(right[~stream.updated])
        ages.append(stream.age[~stream.updated])
    hits, ages = np.concatenate(hits), np.concatenate(ages)
    print(f"{name:<16}" + "".join(f"{hits[(ages >= low) & (ages < low + 32)].mean():>10.2f}" for low in (0, 32, 64)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">what is left of one fact after m more writes (d = 64)
  m =  16: measured 0.76, (1 - 1/d)^m = 0.78
  m =  64: measured 0.37, (1 - 1/d)^m = 0.36
  m = 128: measured 0.13, (1 - 1/d)^m = 0.13
untouched facts at 64 facts, right answers by the number of writes since
                   0 to 31  32 to 63  64 to 95
sum                   0.91      0.92      0.91
decay (tuned)         0.98      0.81      0.51
delta rule            0.97      0.77      0.54</pre>
</details>

<details>
<summary>Help - how should I read the second table?</summary>

The sum keeps facts of every age equally well (0.91 to 0.92). The delta rule and the decay both read the newest facts best (0.97 and 0.98) and are down to about half for the oldest. The decay fades everything by a fixed factor, and the delta rule loses a little to every overlap. At this size the result looks the same.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Give the sum every chance

So far the keys were random and we fixed the rule by hand. A trained model can choose its keys, its values and how strongly it writes. Maybe the plain sum can then replace facts, too?

It needs one thing first. Write the same facts in another order, and the sum ends up with exactly the same matrix. So it can't know which value came last, and no training can change that. That's why every model below also gets a **position** at each write.

We train five small models. Each memory has 32 × 32 numbers:

- **sum**: learned keys and values, and a learned write strength between 0 and 1 at every token
- **sum + 1 gate**: before each write, the token also chooses a number between 0 and 1 that multiplies the whole memory. It can forget when it wants to, not at a fixed rate. (This is the idea of the matrix memory in [5.7] Griffin, xLSTM, Hyena and Hybrid Models.)
- **sum + 32 gates**: the same with one number for each of the 32 key channels. It can clear some rows of the memory and leave the others alone.
- **delta rule**: the same as the sum, but it writes the difference
- **two layers of sum**: two sum memories, one after the other, so two matrices instead of one

You write the delta rule. A loop over the tokens would be slow to train, so here is a trick. Every write adds something along its own key, so a delta memory is also a sum: $S_t = \sum_{s\le t} k_s u_s^\top$. It just writes other vectors $u_s$ than the values:
$$u_t = \beta_t\Big(v_t - \sum_{s<t}(k_t\cdot k_s)\,u_s\Big)$$
Here $\beta_t$ is the write strength, and the sum in the brackets is what the memory says for $k_t$ before the write. Each $u_t$ needs only earlier ones, so this is a **triangular** system of equations. Bring all $u$ to one side, and `t.linalg.solve_triangular` finds them in one call.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `delta_mixer`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`q`, `k` and `v` have shape `(batch, seq, d)`, and all `q` and `k` have length 1. `write` has shape `(batch, seq, 1)` and holds $\beta_t$. Return what every position reads from the delta memory right after its own write, shape `(batch, seq, d)`.

1. Bring all $u$ in the equation above to one side: what is the matrix $M$ in $Mu = \beta v$?
2. Solve for $u$.
3. Read with `q`, exactly as from a sum memory that wrote `u`.

A loop over the positions is also a correct answer and passes the test, but the training below will take longer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def delta_mixer(q: Tensor, k: Tensor, v: Tensor, write: Tensor) -> Tensor:
    """What every position reads from a delta-rule memory, computed for all positions at once."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    earlier = (k @ k.transpose(-1, -2)).tril(-1)  # overlap of every key with the keys before it
    system = t.eye(k.shape[1], dtype=k.dtype, device=k.device) + write * earlier
    u = t.linalg.solve_triangular(system, write * v, upper=False)
    return (q @ k.transpose(-1, -2)).tril() @ u
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_delta_mixer(delta_mixer)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Row $t$ of the system says: $u_t$ plus something times the earlier $u_s$ equals $\beta_t v_t$. What stands on the diagonal of $M$, and what stands below it? Which rows does $\beta$ multiply?
</details>

<details>
<summary>Help - why may the read include the diagonal, but the system may not?</summary>

A position reads after its own write, so its own $u_t$ counts. But the difference it writes is taken from the memory **before** the write.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Each model trains for 1,500 steps on 4 to 64 facts, half of them written twice. `utils.overwrite_batch` makes the writes and then asks once for every fact. As a control, we also shuffle the order of the writes after the right answers are fixed. The cell trains 25 models, five seeds of each kind, so it takes a few minutes.

**Make a prediction first:** at 8 facts, which of the five get above 0.95 on the replaced **and** the untouched facts?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

OVERWRITE_MODELS = {  # name: (memory, layers, keep gates)
    "sum": (utils.sum_mixer, 1, 1),  # has a gate, but doesn't use it
    "sum + 1 gate": (utils.gated_mixer, 1, 1),
    "sum + 32 gates": (utils.channel_gated_mixer, 1, D_MODEL),
    "delta rule": (lambda q, k, v, write, keep: delta_mixer(q, k, v, write), 1, 1),
    "two layers of sum": (utils.sum_mixer, 2, 1),
}
N_TRAINED, FIVE_SEEDS = (4, 8, 16, 32, 64), range(5)


def replaced_and_untouched(model, n_facts, shuffle_order=False, **kwargs):
    """The two scores of `replace_and_keep`, for a trained model on 512 fresh sequences."""
    batch = utils.overwrite_batch(512, n_facts, seed=10_000 + n_facts, shuffle_order=shuffle_order)
    with t.no_grad():
        right = model(batch, **kwargs).argmax(-1) == batch.answers
    return float(right[batch.updated].float().mean()), float(right[~batch.updated].float().mean())


overwrite_models = {name: [] for name in OVERWRITE_MODELS}
for name, (mixer, n_layers, n_gates) in OVERWRITE_MODELS.items():
    for seed in tqdm(FIVE_SEEDS, desc=name, leave=False):
        model = utils.OverwriteLM(mixer, D_MODEL, seed, n_layers, n_gates)
        overwrite_models[name].append(utils.train_overwrite_lm(model, seed=seed))
trained = {name: np.array([[replaced_and_untouched(model, n) for n in N_TRAINED] for model in runs]) for name, runs in overwrite_models.items()}
no_order = {name: np.median([replaced_and_untouched(model, 8, shuffle_order=True) for model in runs], 0) for name, runs in overwrite_models.items()}

print("parameters:", {name: sum(p.numel() for p in runs[0].parameters()) for name, runs in overwrite_models.items()})
print(f"{'replaced / untouched':<20}" + "".join(f"{str(n) + ' facts':>14}" for n in N_TRAINED) + f"{'8, order shuffled':>20}" + "    (median of five seeds)")
for name, runs in trained.items():
    print(f"{name:<20}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in np.median(runs, 0)) + f"{no_order[name][0]:>13.2f} /{no_order[name][1]:>5.2f}")
print("the smaller of the two scores, lowest and highest of five seeds")
for name, runs in trained.items():
    print(f"{name:<20}" + "".join(f"{low:>8.2f}-{high:.2f}" for low, high in zip(runs.min(-1).min(0), runs.min(-1).max(0))))
utils.plot_replace_and_keep(trained, N_TRAINED, "Trained models: can a memory learn to replace one fact?", "facts in the memory")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/learned_overwrite.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">parameters: {'sum': 16690, 'sum + 1 gate': 16690, 'sum + 32 gates': 17713, 'delta rule': 16690, 'two layers of sum': 20916}
replaced / untouched       4 facts       8 facts      16 facts      32 facts      64 facts   8, order shuffled    (median of five seeds)
sum                    0.87 / 0.98   0.77 / 0.93   0.67 / 0.83   0.54 / 0.64   0.39 / 0.43         0.48 / 0.93
sum + 1 gate           0.86 / 0.98   0.75 / 0.93   0.66 / 0.84   0.55 / 0.64   0.41 / 0.43         0.48 / 0.94
sum + 32 gates         0.93 / 0.98   0.86 / 0.94   0.75 / 0.85   0.58 / 0.64   0.42 / 0.43         0.47 / 0.95
delta rule             1.00 / 1.00   0.98 / 0.98   0.92 / 0.92   0.70 / 0.72   0.46 / 0.44         0.48 / 0.98
two layers of sum      0.98 / 1.00   0.93 / 0.97   0.83 / 0.90   0.64 / 0.70   0.45 / 0.47         0.49 / 0.97
the smaller of the two scores, lowest and highest of five seeds
sum                     0.86-0.88    0.76-0.79    0.66-0.67    0.54-0.56    0.38-0.41
sum + 1 gate            0.86-0.89    0.75-0.78    0.65-0.66    0.53-0.57    0.40-0.42
sum + 32 gates          0.60-0.94    0.60-0.87    0.54-0.75    0.49-0.60    0.39-0.43
delta rule              0.99-1.00    0.98-0.98    0.91-0.92    0.68-0.73    0.42-0.44
two layers of sum       0.97-1.00    0.92-1.00    0.81-0.97    0.62-0.76    0.42-0.49</pre>
</details>

32 gates can clear the rows that red uses. Why isn't that enough here? And when would it be?

<details>
<summary>Answer</summary>

Clearing red's rows works if red has rows of its own. With 32 channels, at most 32 keys can have that, and here there are 256 possible keys. So red shares its rows with many others, and clearing them hurts those, too. With a few keys that don't overlap, the gates would be enough, and no memory would have to look at itself before a write.

The 32 gates do help. At 8 facts they get 0.86 of the replaced facts right, against 0.77 for the sum and 0.75 for a single gate. One of the five seeds trained badly: that's the lowest thin green line. The delta rule gets 0.98. It doesn't clear rows. It removes what is stored along one direction, and that direction can be any key.

With the order of the writes shuffled, every model is down to about half on the replaced facts, and the untouched ones stay as they were. So all of them use the order. At 64 facts, twice as many as there are channels, all five are close together.

And the two layers of sum get between 0.92 and 1.00 at 8 facts, depending on the seed. Neither layer looks into its own memory before it writes. How do they do it?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Has it invented the delta rule?

Two plain sums, one after the other, come close to your delta rule, and in some seeds they beat it. Nobody told them how. At the write red → C, the first layer can read what red was. So the second layer *could* write C minus A. But there is a simpler explanation:

- **It subtracts.** The second layer writes C and takes away A.
- **It shouts.** The first layer only notices that red has been written before. The second layer then writes C louder, and C beats A.

Both give the right answer. They disagree on one point: does the second layer's write depend on **which** old value it was?

So we make a twin of each sequence. Only the first red write is different: red → F instead of red → A, with a value F that appears nowhere in the original. We run the twin and take out one single vector, the one its second layer writes at red → C. We put it into the original run in place of the original vector. Everything else stays, so the original run never sees an F.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - transplant one write

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

You get a `model`, a `batch` and `swap = utils.swap_old_value(batch)`, which has these fields:

- `swap.batch`: the twins. In each sequence one fact's first value was changed.
- `swap.update` `(batch,)`: the position of that fact's second write (red → C)
- `swap.other_old` `(batch,)`: the twin's old value (F)

And the model offers two calls:

- `model.written(batch)` returns what the last layer writes, shape `(batch, writes, d)`.
- `model(batch, written=vectors)` runs the model with `vectors` in place of what its last layer would write. It returns logits of shape `(batch, facts, 16)`, one row for each question.

Return the change in **F's logit** at every question, shape `(batch, facts)`: with the transplant minus without it. Transplant only the vector at `swap.update`.

**Make a prediction first:** when we ask for red, does F's logit rise, fall or stay the same? What does each of the two explanations say? And what happens when we ask for a fact nobody touched?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def transplant_update(model, batch, swap) -> Tensor:
    """Change in the logit of the twin's old value at every question, after transplanting the twin's update vector."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = t.arange(len(swap.update))
    with t.no_grad():
        vectors = model.written(batch).clone()
        vectors[rows, swap.update] = model.written(swap.batch)[rows, swap.update]
        change = model(batch, written=vectors) - model(batch)
    return change[rows, :, swap.other_old]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_transplant_update(transplant_update)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

This is activation patching with a single position. Which run is the patched one, and which one only donates a vector? You need one position per sequence, and it differs from sequence to sequence: index with two tensors.
</details>

<details>
<summary>Help - my result has the shape (batch, batch, facts)</summary>

`x[:, position]` with a tensor of positions takes all of these positions from every sequence. To take one position from each, index the sequences with `t.arange(batch)`, too.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

batch = utils.overwrite_batch(2048, 8, seed=77)
swap = utils.swap_old_value(batch)
rows = t.arange(len(swap.query))
at_red, at_untouched = [], []
for model in overwrite_models["two layers of sum"]:
    change = transplant_update(model, batch, swap)
    at_red.append(change[rows, swap.query].mean().item())
    at_untouched.append(change[~batch.updated].mean().item())

print("change in F's logit after the transplant")
for seed, (red_change, untouched_change) in enumerate(zip(at_red, at_untouched)):
    print(f"  seed {seed}: asked for red {red_change:+.2f}, asked for a fact nobody touched {untouched_change:+.2f}")
intact = np.median([replaced_and_untouched(model, 8) for model in overwrite_models["two layers of sum"]], 0)
hidden = np.median([replaced_and_untouched(model, 8, hide_first_read=True) for model in overwrite_models["two layers of sum"]], 0)
print(f"8 facts, replaced / untouched, median of five seeds: {intact[0]:.2f} / {intact[1]:.2f}")
print(f"the same if the second layer can't see what the first one reads during the writes: {hidden[0]:.2f} / {hidden[1]:.2f}")
utils.plot_transplant(at_red, at_untouched, "What one transplanted write does to F (one line per trained model)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transplanted_write.png" width="640">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">change in F's logit after the transplant
  seed 0: asked for red -2.20, asked for a fact nobody touched -0.29
  seed 1: asked for red -1.88, asked for a fact nobody touched -0.23
  seed 2: asked for red -2.39, asked for a fact nobody touched -0.29
  seed 3: asked for red -2.89, asked for a fact nobody touched +0.10
  seed 4: asked for red -1.99, asked for a fact nobody touched -0.05
8 facts, replaced / untouched, median of five seeds: 0.93 / 0.97
the same if the second layer can't see what the first one reads during the writes: 0.57 / 0.95</pre>
</details>

Which explanation is right? And why did we need an F that never appears?

<details>
<summary>Answer</summary>

**It subtracts.** With the twin's vector, F's logit falls by 1.9 to 2.9 when we ask for red, in all five models. The original sequence never contained an F. So the vector says "C, and not F", and in the original run it says "C, and not A". A model that only shouts would write the same vector in both runs, and nothing would change.

At facts nobody touched, F moves by -0.29 to +0.10. The minus sits under red's key, where it belongs.

F has to be new, or we couldn't tell. A's logit can be low for many reasons, but nothing else in the original run could push F down.

The last two lines test the other half of the explanation. If the second layer can't see what the first one reads during the writes, the replaced facts fall from 0.93 to 0.57, and the untouched ones only from 0.97 to 0.95. So the first layer looks, and the second one writes new minus old. The model has put together **your delta rule** from two parts that can't do it alone.

Two limits: this doesn't say that subtracting is *all* it does. It may also write C a bit louder. And we don't need to run the test on one layer of sum. Its write sees only its own token, so the change is exactly zero by construction.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 6️⃣

| What we claim | What shows it |
|---|---|
| A sum keeps facts but can't replace one. A decay buys one with the other. The delta rule does both until the memory gets crowded. | The race at 32 facts: 0.48 / 0.99, 0.84 / 0.84 and 0.98 / 0.96. At 128 facts the delta rule keeps the least. |
| The delta rule loses $1/d$ of an old fact with every other write. | After 64 writes with $d = 64$, 0.37 is left. The formula says 0.36. |
| Gates can't stand in for it when many keys share the channels. | Trained models at 8 facts, replaced: 0.86 with 32 gates, 0.98 with the delta rule. |
| Two layers of plain sums learn to subtract the old value. | One transplanted vector lowers F's logit at red, and hardly anywhere else, in five of five models. |

The delta rule isn't only a toy. In the released Qwen3.5-0.8B, 18 of the 24 layers use it, together with a gate for the whole memory.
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
You've built four memories, loaded a released RWKV and trained tiny models on recall and on facts that change. We ran five more experiments, changing one thing each time, and we haven't shown you any of them. Before you see them, predict them.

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

**Scoring.** Every question asks for an interval. The right one gives full points, any other gives nothing.
The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The measures.** Questions 1 and 2 are about **accuracy on the twelve overwrite episodes** of Part 4 (a number from 0 to 1). Question 3 is about **recall at the queries**, as in Part 5, averaged over seeds 0, 1 and 2. Question 4 is about the **replaced facts** in Part 6's race between hand-set memories. Question 5 is a number of tokens.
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
| below 0.4 | 0.4 to 0.6 | 0.6 to 0.8 | 0.8 to 0.95 | 0.95 or more |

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

## Q4. Half a step &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** With step 1, your delta memory read 0.86 of the replaced facts right at 64 facts.

**This question changes.** The memory now writes only half of the difference, every time.

```diff
- replace_and_keep(delta_memory, streams)
+ replace_and_keep(lambda keys, values: delta_memory(keys, values, step=0.5), streams)     # 64 facts
```

Its share of right answers on the **replaced** facts is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.45 | 0.45 to 0.6 | 0.6 to 0.88 | 0.88 or more |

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
        "Q1": Interval("e", points=2),
        "Q2": Interval("b", points=3),
        "Q3": Interval("d", points=4),
        "Q4": Interval("e", points=3),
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

**Answer: b.** With no decay, retention answers 6 of 12, the same as the kernel average.

**The mental model.** Without a decay the old and the new red write have equal weight, the readout is a tie between their values, and `argmax` picks the lower index: right when the new value sorts first, wrong when the old one does, which is half of the ordered pairs.
Part 4's try-it cell showed this tie for one episode.

If you chose c or higher, you took retention itself to prefer recent writes; it's the decay that does.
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
<summary>Reveal - Q4: half a step</summary>

| delta rule, 64 facts | replaced | untouched |
| --- | --- | --- |
| step 1 | 0.864 | 0.760 |
| step 0.5 | 0.920 | 0.897 |

**Answer: e.** Half a step is better, and on both kinds of facts.

**The mental model.** Follow red with step 0.5. The first write leaves 0.5 of A. The second one removes half of what is there and adds half of C: 0.25 of A and 0.5 of C. So C counts twice as much as A, like a decay that hits only red. That's enough, because the answer is the largest value, not an exact one.
And each write now disturbs the other keys less. In your derivation, a fact loses only half as much with every other write.

If you chose b or c, you expected half a step to leave an even mix of A and C. If you chose d, you saw that C still wins, but not that a smaller step also makes less noise.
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
- **A bigger memory holds more pairs** (Q3): 0.796 for a 64 × 64 memory against 0.484 for a 32 × 32 one at 64 pairs.
- **A write has to win, not to be exact** (Q4): with half a step the new value still counts twice as much as the old one, and the other facts are disturbed less (0.920 and 0.897 against 0.864 and 0.760).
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
    right = [retention_parallel(np.repeat(e["query"][None, :], 3, axis=0), e["keys"], e["values"], gamma)[-1].argmax() == e["answer"] for e in episodes]
    return float(np.mean(right))


q1, q2 = overwrite_accuracy(0.9), overwrite_accuracy(1.0)
q3_models = {"linear": [utils.TinyRecallLM(MIXERS["linear"], 64, seed) for seed in SEEDS]}
for seed, model in zip(SEEDS, q3_models["linear"]):
    utils.train_recall_lm(model, mqar_batch, seed=seed)
    model.eval()
q3_runs = recall_vs_pairs(q3_models, (64,))["linear"][:, 0]
q3 = float(q3_runs.mean())
q4_streams = [utils.fact_stream(64, D_KEY, seed=200_000 + i) for i in range(200)]
half_step = replace_and_keep(lambda keys, values: delta_memory(keys, values, step=0.5), q4_streams)
full_step = replace_and_keep(delta_memory, q4_streams)
q4 = half_step[0]
q5 = float(np.median(horizons[11]))

print(f"Q1: retention, gamma 0.9, twelve episodes: {q1:.3f}")
print(f"Q2: retention, gamma 1.0, twelve episodes: {q2:.3f}   (kernel average: 0.500)")
print(f"Q3: linear, d = 64, 64 pairs, seeds 0 to 2: {np.round(q3_runs, 3).tolist()}  mean {q3:.3f}")
print(f"Q4: delta rule, 64 facts, replaced / untouched: step 0.5 {half_step[0]:.3f} / {half_step[1]:.3f}, step 1 {full_step[0]:.3f} / {full_step[1]:.3f}")
print(f"Q5: RWKV-4 169M, layer 11, median horizon: {q5:.0f} tokens")
utils.plot_quiz_runs(
    {"Q1\nγ 0.9": q1, "Q2\nγ 1.0": q2, "Q3\nlinear d=64\n64 pairs": q3, "Q4\nstep 0.5\nreplaced": q4, "step 0.5\nuntouched": half_step[1], "step 1\nreplaced": full_step[0], "step 1\nuntouched": full_step[1]},
    "Accuracy in the quiz runs (Q5 is a number of tokens: see above)", "accuracy or recall", {"guessing among 16 values": 1 / utils.N_VALUES},
)

# the written key must still be what these runs produce
assert letter(q1, [0.25, 0.5, 0.75, 0.99]) == quiz.questions["Q1"].key, "Q1 key has drifted"
assert letter(q2, [0.4, 0.6, 0.8, 0.95]) == quiz.questions["Q2"].key, "Q2 key has drifted"
assert letter(q3, [0.5, 0.65, 0.75, 0.9]) == quiz.questions["Q3"].key, "Q3 key has drifted"
assert letter(q4, [0.3, 0.45, 0.6, 0.88]) == quiz.questions["Q4"].key, "Q4 key has drifted"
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
Q4: delta rule, 64 facts, replaced / untouched: step 0.5 0.920 / 0.897, step 1 0.864 / 0.760
Q5: RWKV-4 169M, layer 11, median horizon: 470 tokens
The written key matches these runs.</pre>
</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each bar is one quiz run. Q1 and Q2 are accuracy on the twelve overwrite episodes: 1.000 with γ = 0.9 and 0.500 with γ = 1.0. Q3 is linear attention with a 64-dimensional memory at 64 pairs (0.796).
The four bars on the right belong to Q4, the delta rule at 64 facts: 0.920 of the replaced and 0.897 of the untouched facts with step 0.5, and 0.864 and 0.760 with step 1. The dotted line is guessing (0.0625). Q5 is a number of tokens (470) and isn't in the figure.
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

- **Model size and training.** The main comparison uses one layer, width 32, 13,488 parameters and 1,500 steps per run. The point where recall reaches half depends on those choices. The wider model changes both memory size and parameter count.
- **One layer, one head, one decay.** Retention here has a single γ = 0.99 and no rotation; the real RetNet has several heads with different decays and a gated stack. RWKV's per-channel decays, which Part 3 reads, are exactly what this retention model lacks.
- **Recall is one task.** A fixed-size memory can be a good fit for other tasks (the state-tracking of 5.5) and a poor one for recall. Nothing here ranks the architectures as language models.
- **Part 6 is one small task.** We chose the learning rate after a first look at the results. With one three times smaller, the delta rule also wins at 8 and 16 facts, but at 64 facts it falls behind the models with gates.
  In the race with random keys, its lead over the tuned decay shrinks with the memory: about 0.13 at 32 facts with 64-dimensional keys, about 0.10 at 16 facts with 32-dimensional ones.
- **The RWKV check covers four blocks of the released model.** We compared blocks 1 to 4 on a 16-token prompt, not the embedding, the first block's extra layer norm, the later blocks' rescaling, the output head or generation.
- **A horizon is a threshold on a coefficient, not a context length.** A large key can make an old write matter long after its weight has fallen below 1%.

## Anomaly hunt

Why is the shuffled-value control above chance (1/16) at 4 pairs, and why does it come down as the pairs go up? Work out what a model that reads the memory perfectly scores when the values are permuted among 4 pairs, then among 64.
Then change the **task**, not the seed: ask for the *first* value written under a key that is written twice. Predict which of the three models is hurt, before you run it.

**A released model.** Qwen3.5-0.8B has 18 layers with a gated delta rule and 6 with ordinary attention. We gave the base model lists of six facts with one change. It mostly repeated the newest value on the list, whatever we asked for, so there was nothing to explain.
Does a larger model, or one tuned to follow instructions, replace one fact and keep the others? And which of the two kinds of layers does it?

**Open questions.** Does linear attention with a larger feature map (more dimensions after the map, as in Based) hold more pairs at the same parameter count? Where does the recall of the real RWKV-4 169M give out on this task, with the pairs written as text?

## Further reading

- [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236): positive-kernel normalization and recurrent states.
- [Retentive Network](https://arxiv.org/abs/2307.08621): retention, multi-scale heads and three computation schedules.
- [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048): token shift, WKV and channel mixing.
- [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927): the multi-query associative recall task.
- [Simple linear attention language models balance the recall-throughput tradeoff](https://arxiv.org/abs/2402.18668) (Based): recall against state size.
- [RWKV-LM](https://github.com/BlinkDL/RWKV-LM): the official implementation.
- [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174): linear attention as a memory that is written to, and the delta rule for changing one entry.
- [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484) (DeltaNet): how to train it without a loop over the tokens.
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464): the delta rule together with a decay gate, the form used in released models.
'''

