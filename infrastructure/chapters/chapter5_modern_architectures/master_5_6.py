# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A memory instead of an attention matrix", "icon": "1-circle-fill", "subtitle": "(10%)"},
    {"title": "Letting old writes fade", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Where does a fixed-size memory run out?", "icon": "3-circle-fill", "subtitle": "(15%)"},
    {"title": "Replace one fact, keep the rest", "icon": "4-circle-fill", "subtitle": "(35%)"},
    {"title": "Inside an RWKV-4 block", "icon": "5-circle-fill", "subtitle": "(15%)"},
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
Write `red → A`, then `blue → B`, then overwrite `red → C`. Now ask for red, and ask for blue. The memory is one matrix of fixed size. Will it answer C and B? Will it mix up A and C? Or will it get red right and lose blue on the way?

That's the question of this lesson, and every part takes it a step further. First we build the simplest memory of fixed size and see what it does with red. Then we let old writes fade, and measure how many facts fit into such a memory at all.

In Part 4 you build a memory that looks at what it holds before it writes, race it against the others, and open up trained models to see what they write when a fact changes. At the end we look inside a released model, RWKV-4, and read off how fast its memory fades.

We start with NumPy examples that you can work through by hand. The trained models are tiny PyTorch ones, and everything runs on a CPU.

In this section you will:

- write causal kernel attention as a memory of fixed size, and look at what it holds after an overwrite
- compute retention three ways, check that they agree, and test it on twelve overwrites
- train softmax, linear and retention models of the same width and plot recall against the number of pairs, with shuffled values as a control
- build a memory that looks before it writes, and test which memories can replace one fact and keep the others
- move a single write from one run of a trained model into another, to find out what it says
- build the core of an RWKV-4 block, run the released 169M weights through it, and measure how quickly each channel forgets
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.1] Transformers from Scratch and [5.3] Mamba from Scratch.

The end of Part 4 uses activation patching and direct logit attribution. It explains both, and [1.2] Intro to Mech Interp has more on them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A memory instead of an attention matrix

You'll write attention without the softmax, first as a matrix of weights and then as a memory of fixed size that is updated one token at a time. Then you'll overwrite a fact and look at what the memory holds.

> ##### Learning Objectives
>
> - Implement the parallel form of kernel attention
> - Implement the recurrent form, and see that its state doesn't grow with the sequence
> - Explain what a sum can and can't know about the order of its writes

### 2️⃣ Letting old writes fade

You'll multiply the memory by a number below 1 at every step. That's retention, the operator of RetNet. You'll compute it token by token and in chunks, and test it on twelve overwrites.

> ##### Learning Objectives
>
> - Implement the recurrent and the chunkwise form of retention, and check them against the parallel one
> - Turn a decay into the number of tokens a write survives
> - Compare kernel attention, retention and softmax on the same overwrites

### 3️⃣ Where does a fixed-size memory run out?

You'll train softmax, linear and retention models of the same size and compare the fraction of correct answers as you add more distinct key-value pairs.

> ##### Learning Objectives
>
> - Implement linear attention in PyTorch and check that its state is d × d
> - Measure recall at the queries only, on the same fresh sequences for every model
> - Compare three mixers against chance and a shuffled-value control

### 4️⃣ Replace one fact, keep the rest

You'll build a memory that looks at what it holds before it writes, and race it against a sum and a well-chosen decay. Then five kinds of trained models try the same task, and you'll test explanations of how one kind does it. This is the longest part.

> ##### Learning Objectives
>
> - Implement the delta rule, one write at a time and for a whole sequence at once
> - Measure replaced and untouched facts apart, against a fairly tuned opponent
> - Work out how fast each memory loses a fact that nobody touched
> - Transplant a single write between two runs, to tell several explanations apart

### 5️⃣ Inside an RWKV-4 block

You'll write the weighted average at the heart of RWKV-4 so that it can't overflow, put a block together, load the released 169M weights into it, and measure how quickly each channel discounts an old write.

> ##### Learning Objectives
>
> - Implement the numerically stable WKV operator, and compose it with the token shift and channel mixing into a block
> - Check your block against the released checkpoint in `transformers`
> - Turn RWKV's raw decay parameter into a memory horizon, and compare layers

### 🎯 Held-out Quiz

Five questions about decay, width, the step of a write and how fast a write fades. Use the measurements you've made to explain your predictions.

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

Everything runs on a CPU. Part 3 trains nine tiny models and Part 4 trains 25. Part 5 downloads the released RWKV-4 169M checkpoint (about 0.7 GB, once). Everything else takes seconds.
A full run of the notebook, quiz runs included, took 7 to 11 minutes on the CPU of a 24-core Intel Core Ultra 9 285HX laptop that was busy with other work, with the checkpoint already downloaded. More than half of that is the training in Part 4.
With another number of CPU threads, the trained models come out a little different, so your numbers for them may differ from the printed ones.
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
from torch import Tensor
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
Here is the simplest memory of fixed size. Take a matrix $S$ with one row for each key feature and one column for each value feature, and start with zeros. To write the value $v$ under the key $k$, add $\phi(k)\,v^\top$. To read with a query $q$, compute $\phi(q)^\top S$.

This is attention without the softmax. Softmax attention gives an earlier write the weight $\exp(q\cdot k)$. **Kernel attention** gives it the weight $\phi(q)^\top\phi(k)$, where the feature map $\phi$ has no negative entries. The output is again a weighted average:
$$y_t=\frac{\phi(q_t)^\top\sum_{s\leq t}\phi(k_s)v_s^\top}{\phi(q_t)^\top\sum_{s\leq t}\phi(k_s)}$$

Both sums can be carried along from token to token. The upper one is the memory $S$, with shape `(feature, value)`. The lower one is a vector $z$ with shape `(feature,)`. Neither grows with the sequence.
It isn't softmax in disguise: another weight gives other answers. And if a query matches nothing that was written, the denominator is zero. We return zero then.

Real keys have negative entries, so models apply a map like $\phi(x)=\mathrm{ELU}(x)+1$, which is $x+1$ for $x\ge 0$ and $e^x$ below. Our toy keys are one-hot, with red = `[1, 0]` and blue = `[0, 1]`. They have no negative entries, so in this part we use them as they are.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def positive_features(x):
    """ELU(x) + 1: x + 1 where x >= 0, and exp(x) below. Never negative, and exp never sees a large number."""
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, x, 0) + np.exp(np.minimum(x, 0))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

real_key = [-2.0, -0.5, 0.0, 3.0]
print("a key with negative entries:", real_key)
print("after the feature map:      ", positive_features(real_key).round(3).tolist())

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

`q` and `k` have shape `(time, feature)`, and `v` has shape `(time, value)`. Compute what every position reads, all at once:

1. Compare every query with every key. That gives a `(time, time)` matrix.
2. A position may only look at itself and at earlier positions. Set all other entries to zero.
3. Divide each row by its sum, and average the values with it. A row that sums to zero reads zero.

Raise a `ValueError` if `q` or `k` has a negative entry. Weights of both signs could add up to zero, and then the average means nothing.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def kernel_attention_parallel(q, k, v):
    """What every position reads, from the (time, time) matrix of weights. q and k have no negative entries."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    q, k, v = np.asarray(q, dtype=float), np.asarray(k, dtype=float), np.asarray(v, dtype=float)
    if np.any(q < 0) or np.any(k < 0):
        raise ValueError("Kernel attention needs features without negative entries")
    weights = np.tril(q @ k.T)
    total = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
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

NumPy has a function that keeps the lower triangle of a matrix. Does it keep the diagonal, too? For the empty rows, read about the arguments `out` and `where` of `np.divide`: what is in the result where you don't divide?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Red, blue, red

Red → A, blue → B, red → C. After every write we ask for red.

**Make a prediction first:** what does the memory say for red at the end: A, C, or a mixture?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

red, blue = np.array([1.0, 0.0]), np.array([0.0, 1.0])
keys, values = np.array([red, blue, red]), np.eye(3)  # red → A, blue → B, red → C
ask_red = np.array([red, red, red])
reads = kernel_attention_parallel(ask_red, keys, values)
display(pd.DataFrame(reads, index=["after red → A", "after blue → B", "after red → C"], columns=["A", "B", "C"]))

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(reads[:, 0], marker="o", label="A, the old value")
ax.plot(reads[:, 2], marker="o", label="C, the new value")
ax.plot(kernel_attention_parallel(ask_red, keys, np.zeros_like(values))[:, 0], "--", color="grey", label="control: all values zero")
ax.set(xticks=range(3), xticklabels=["red → A", "blue → B", "red → C"], xlabel="last write", ylabel="weight in the answer for red", title="What the sum says for red")
ax.legend()
fig.tight_layout()
plt.show()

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
Nobody deleted anything. What would you have to change so that red answers only C?

<details>
<summary>Answer</summary>

The memory says half A and half C. Both writes have the same key, so both get the same weight, and the average of A and C comes out. Blue plays no part: its key has nothing in common with red's.

To get C alone, the memory would have to give the newer write more weight, or take the old one out. The next parts try the first idea, and Part 4 the second.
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

Now compute the same reads with a memory instead of a matrix of weights. Go through the positions one by one. At each, first **write** the key and the value, then **read** with the query. So every position also sees its own write, as on the diagonal above.

Return `(outputs, S, z)`: all reads, the final memory `S` of shape `(feature, value)`, and the final `z` of shape `(feature,)`. Don't build the `(time, time)` matrix. As before, a read that matches nothing is zero.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def kernel_attention_recurrent(q, k, v):
    """The same reads, from a memory that is updated one token at a time. Returns (outputs, S, z)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    q, k, v = np.asarray(q, dtype=float), np.asarray(k, dtype=float), np.asarray(v, dtype=float)
    S, z = np.zeros((k.shape[1], v.shape[1])), np.zeros(k.shape[1])
    outputs = np.zeros((len(q), v.shape[1]))
    for i in range(len(q)):
        S += np.outer(k[i], v[i])
        z += k[i]
        total = q[i] @ z
        if total > 0:
            outputs[i] = q[i] @ S / total
    return outputs, S, z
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

One write changes the whole matrix `S`. Which product of a key and a value has the shape `(feature, value)`?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What the matrix knows

Now write the same three facts in another order: red → C first, then blue → B, then red → A.

**Make a prediction first:** will the final memory $S$ be different?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

_, S, z = kernel_attention_recurrent(ask_red, keys, values)
_, S_other_order, _ = kernel_attention_recurrent(ask_red, keys[::-1], values[::-1])
for name, matrix in {"red → A first, red → C last": S, "red → C first, red → A last": S_other_order}.items():
    print(name)
    print(pd.DataFrame(matrix, index=["red", "blue"], columns=["A", "B", "C"]), "\n")
print("z, how much was written into each row:", z.tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">red → A first, red → C last
        A    B    C
red   1.0  0.0  1.0
blue  0.0  1.0  0.0 

red → C first, red → A last
        A    B    C
red   1.0  0.0  1.0
blue  0.0  1.0  0.0 

z, how much was written into each row: [2.0, 1.0]</pre>
</details>

What follows for red?

<details>
<summary>Answer</summary>

The two matrices are the same. A sum doesn't depend on the order of its terms. So the information which value came last isn't hard to read, it isn't there. No query can find it, and no training of the readout either.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Kernel attention can be computed with a matrix of weights or with a memory of fixed size. Both give the same answers.
- After red → A and red → C, the memory holds both with the same weight. It doesn't know which came last.
- So a memory that can change its mind has to treat a new write differently from an old one. Fading is the simplest way to do that.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Letting old writes fade
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The sum of Part 1 can't prefer C, because all its writes have the same weight. The simplest repair is to let old writes fade. **Retention** multiplies the whole memory by a number γ between 0 and 1 before each write:
$$S_t=\gamma S_{t-1}+k_tv_t^\top,\qquad y_t=q_t^\top S_t$$

Written out, $y_t=\sum_{s\leq t}\gamma^{t-s}(q_t^\top k_s)\,v_s$. A write that is $n$ steps old counts $\gamma^n$.

One more thing is different: retention doesn't divide by the sum of the weights, so queries and keys may have negative entries. The real RetNet has several heads with different γ, rotates queries and keys with the position, and adds normalisation and gates. We build the core, with one head.

The parallel form is short, so here it is: the matrix of Part 1 times a matrix of decays. With γ = 0 only the current write counts, and with γ = 1 nothing fades.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def retention_parallel(q, k, v, gamma):
    """What every position reads, from the whole (time, time) matrix of weights."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must lie between 0 and 1")
    lag = np.arange(len(q))[:, None] - np.arange(len(q))[None, :]
    decay = np.where(lag >= 0, gamma ** np.maximum(lag, 0), 0.0)
    return ((q @ k.T) * decay) @ v


def decay_horizon(gammas, remaining=0.01):
    """After how many tokens is at most `remaining` of a write left? The smallest n with gamma^n <= remaining."""
    g = np.asarray(gammas, dtype=float)
    if np.any((g < 0) | (g > 1)) or not 0 < remaining < 1:
        raise ValueError("Invalid decay or threshold")
    horizon = np.where(g == 0, 1.0, np.inf)  # gamma 0 forgets at once, gamma 1 never
    fades = (g > 0) & (g < 1)
    horizon[fades] = np.ceil(np.log(remaining) / np.log(g[fades]))
    return horizon

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for gamma in (0.3, 0.7, 0.95):
    print(f"γ = {gamma:<4}: 1% of a write is left after {decay_horizon(gamma):.0f} tokens")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `retention_recurrent`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Now the same with a memory. For every position: let the memory fade, write, then read. So the newest write counts fully.

Return `(outputs, S)`, with the final memory `S` of shape `(key, value)`. If you get an `initial` memory, start from it, so that a long sequence can be processed in pieces. Don't change the caller's array.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def retention_recurrent(q, k, v, gamma, initial=None):
    """Retention, one token at a time. Returns (outputs, S)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    S = np.zeros((k.shape[1], v.shape[1])) if initial is None else np.array(initial, dtype=float)
    outputs = np.zeros((len(q), v.shape[1]))
    for i in range(len(q)):
        S = gamma * S + np.outer(k[i], v[i])
        outputs[i] = q[i] @ S
    return outputs, S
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

Try two writes on paper with γ = 0.5. When you read at the second position, how much should each of the two count? Which order of the three steps gives that?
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
> You should spend up to 15 minutes on this exercise.
> ```

The matrix is fast on a GPU, but it grows with the square of the length. The memory stays small, but a loop over the tokens is slow. The chunkwise form takes the good side of both: cut the sequence into chunks, use the matrix within a chunk, and carry the memory from one chunk to the next.

Take a chunk of $B$ tokens, at positions $i=0,\dots,B-1$, and the memory $S_{in}$ from before the chunk:

- Within the chunk, every position reads as in the parallel form.
- It also reads the old memory, which keeps fading: at position $i$ it counts $\gamma^{i+1}$.
- After the chunk, the memory is $\gamma^B S_{in}+\sum_j\gamma^{B-1-j}k_jv_j^\top$.

Return `(outputs, S)`. The last chunk can be shorter than the others.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def retention_chunkwise(q, k, v, gamma, chunk_size):
    """Retention with a matrix inside each chunk and a memory between chunks. Returns (outputs, S)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    S = np.zeros((k.shape[1], v.shape[1]))
    outputs = []
    for start in range(0, len(q), chunk_size):
        qc, kc, vc = (x[start : start + chunk_size] for x in (q, k, v))
        B = len(qc)
        from_before = (qc @ S) * gamma ** np.arange(1, B + 1)[:, None]
        outputs.append(retention_parallel(qc, kc, vc, gamma) + from_before)
        S = gamma**B * S + kc.T @ (vc * gamma ** np.arange(B - 1, -1, -1)[:, None])
    return np.concatenate(outputs), S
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

Do a chunk of two tokens on paper. How often has the old memory faded when the first token reads it? And when the second one does? For the reads within the chunk, you already have a function.
</details>

<details>
<summary>Help - it works for chunks of 1, but not for longer ones</summary>

Compare the final memory first. The last write of a chunk must count fully, and the first one has faded B − 1 times.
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
<summary>Answer</summary>

To about 1e-15. The largest difference between the parallel and the chunked form is 2.2e-16, the rounding error of float64. The three forms are the same sum with different brackets, so there is nothing to approximate.

The last column of the table is a control: with γ = 0 the memory is empty at every token, and the older writes are missing. The figure shows how much an old write counts for three decays.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does fading fix red?

Back to the overwrite. One example could be luck, so we take twelve: red → one of A, B, C, D, then blue → something, then red → a different letter. Every pair of an old and a different new letter comes up once.

We compare three memories on the same writes: the kernel attention of Part 1, retention with γ = 0.5, and ordinary softmax attention, which keeps every key and value. The answer is the letter with the largest weight. If two are tied, `argmax` takes the one that comes first in the alphabet.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def causal_softmax_attention(q, k, v, temperature=1.0):
    """Ordinary causal softmax attention. It keeps every key and value."""
    out = []
    for i, query in enumerate(q):
        scores = k[: i + 1] @ query / temperature
        weights = np.exp(scores - scores.max())
        out.append(weights @ v[: i + 1] / weights.sum())
    return np.asarray(out)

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
**Try it yourself.** Retention with γ = 1 forgets nothing. On the first episode (red → A, blue → B, red → B), what will it return for a query of red?

Predict it, then run the cell. After that, change **one** thing: `play_gamma` back to 0.5, or `play_query` to blue `[0., 1.]`. Does forgetting help when blue's only write is older?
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
## Summary of 2️⃣

- Retention lets every write fade by the factor γ at each step. The parallel, the recurrent and the chunkwise form compute the same thing.
- On the twelve overwrites the kernel average gets 6 right, retention with γ = 0.5 all 12, and softmax attention 9.
- We only asked for red. What a decay does to blue, and to many other facts, is the question of Part 4. First we need to know how many facts fit at all.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Where does a fixed-size memory run out?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The twelve sequences in Part 2 had two red writes and a blue one. Real recall asks a memory to hold dozens of pairs at once. Here is why that's hard for a memory of fixed size.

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
`mqar_batch` makes the data. The keys of one sequence are always distinct. If a key came twice, we'd have to say which of its values we want, and that's the question of Parts 2 and 4.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mqar_batch(batch: int, n_pairs: int, seed: int = 0) -> utils.RecallBatch:
    """Multi-query associative recall: n_pairs writes (key, value), then one question for every key, in a random order.

    keys, values and answers have shape (batch, 2 * n_pairs). A question shows its key and the value N_VALUES, the "?" mark.
    The answers are -100 at the writes, which have none.
    """
    gen = t.Generator().manual_seed(seed)
    keys = t.rand(batch, utils.N_KEYS, generator=gen).argsort(-1)[:, :n_pairs]  # distinct keys
    values = t.randint(0, utils.N_VALUES, (batch, n_pairs), generator=gen)
    order = t.rand(batch, n_pairs, generator=gen).argsort(-1)
    asked, answers = keys.gather(1, order), values.gather(1, order)
    return utils.RecallBatch(
        keys=t.cat([keys, asked], dim=1),
        values=t.cat([values, t.full_like(asked, utils.N_VALUES)], dim=1),
        answers=t.cat([t.full_like(keys, -100), answers], dim=1),
    )

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

example = mqar_batch(batch=1, n_pairs=4)
print("one sequence with 4 pairs")
for name in ("keys", "values", "answers"):
    print(f"  {name:<8}", " ".join(f"{x:>5}" for x in getattr(example, name)[0].tolist()))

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
Linear attention and retention both lose recall well before the pairs reach the memory's 32 dimensions, and there's no sharp edge at 32. Linear goes from 0.970 at 4 pairs to 0.841 at 16, 0.694 at 32, 0.484 at 64 and 0.323 at 128. Retention goes from 1.000 to 0.938, 0.767, 0.523 and 0.329.
At 64 pairs, twice the memory's width, both are right on about half the queries (seed ranges 0.455 to 0.524 for linear and 0.518 to 0.528 for retention). Retention is a little ahead from 4 to 64 pairs. At 128 their means differ by just 0.006.
Guessing uniformly among 16 values gives 0.0625 (the dotted line). The shuffled curve averages **all three mixers and all three seeds**. It falls from 0.276 at 4 pairs to 0.074 at 128. Why might a perfect reader also score above the dotted line? The Bonus asks you to work that out.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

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
# 4️⃣ Replace one fact, keep the rest
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In Part 2 you overwrote red, and a decay gave the right answer every time. But we never asked for blue. In Part 3 every key was written only once. Now we want both at the same time: `red → C` should replace A, and everything else should stay.

A decay can't tell red from blue. It shrinks the whole memory at every write. Here is another idea: **before you write, look at what the memory already says for this key, and write only the difference.**
$$S \leftarrow S + \eta\; k\,\big(v - k^\top S\big)^\top$$

$k^\top S$ is what the memory says for the key $k$ now, and $v$ is what it should say. The keys have length 1, and $\eta$ is the step size. With $\eta = 1$, reading $k$ right after the write gives exactly $v$.
This is the **delta rule**, from 1960. Take away the term $k^\top S$ and you have the plain sum of Part 1. That one term is the subject of this part.

This is the longest part of the lesson. Plan 2 to 2.5 hours. A good place for a break is after the exercise on how long a fact lasts.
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

We write red → A, blue → B, red → C into three memories: the plain sum, retention with γ = 0.5 and the delta rule. In Part 2 the keys for red and blue had nothing in common. Here they overlap a little, as keys in a real model do: red is (1, 0) and blue is (0.6, 0.8), so red · blue = 0.6.

**Make a prediction first:** we ask every memory for red and for blue. Nobody ever wrote anything but B under blue. Which memories still answer B?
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

Only the delta rule gets both right. But look at its answer for blue: 0.64 for B and 0.60 for C. That's close. Nobody ever wrote C under blue, so where does it come from?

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

A decay has a knob, and a badly chosen decay is an easy opponent. So for every number of facts we try twelve decays on **other** streams and keep the one whose smaller score is best. The delta rule gets no such help: its step stays at 1, which copies the new value exactly. All memories have 64 × 16 numbers.

**Make a prediction first:** at 32 facts, how many of the replaced facts does each memory get right? And which memory keeps the untouched facts best at 128 facts, twice as many as the keys have dimensions?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

D_KEY, N_FACTS = 64, (8, 16, 32, 64, 128)
GAMMAS = 1 - np.logspace(-2.6, -0.5, 12)


def best_decay(n_facts, d=D_KEY):
    """The decay whose smaller score is best, chosen on streams that aren't used again."""
    tuning = [utils.fact_stream(n_facts, d, seed=50_000 + i) for i in range(30)]
    return max(GAMMAS, key=lambda gamma: min(replace_and_keep(decay_memory(gamma), tuning)))


race = {name: np.zeros((3, len(N_FACTS), 2)) for name in ("sum", "decay (tuned)", "delta rule")}
chosen = {n: best_decay(n) for n in N_FACTS}
for block in range(3):  # three separate sets of 40 streams
    for j, n in enumerate(N_FACTS):
        streams = [utils.fact_stream(n, D_KEY, seed=1000 * block + i) for i in range(40)]
        for name, write in {"sum": sum_memory, "decay (tuned)": decay_memory(chosen[n]), "delta rule": delta_memory}.items():
            race[name][block, j] = replace_and_keep(write, streams)

crowded = [utils.fact_stream(128, D_KEY, seed=1000 * block + i) for block in range(3) for i in range(40)]
sum_says = np.concatenate([(s.fact_keys @ sum_memory(s.keys, s.values)).argmax(-1)[s.updated] for s in crowded])
new_value, old_value = (np.concatenate([getattr(s, name)[s.updated] for s in crowded]) for name in ("latest", "old"))

print("chosen decays:", {n: round(float(gamma), 3) for n, gamma in chosen.items()})
print(f"{'replaced / untouched':<22}" + "".join(f"{str(n) + ' facts':>14}" for n in N_FACTS))
for name, runs in race.items():
    print(f"{name:<22}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in runs.mean(0)))
print(f"the sum at 128 facts, replaced facts: new value {(sum_says == new_value).mean():.2f}, old value {(sum_says == old_value).mean():.2f}, another one {((sum_says != new_value) & (sum_says != old_value)).mean():.2f}")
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
delta rule               1.00 / 1.00   1.00 / 1.00   0.98 / 0.96   0.86 / 0.77   0.59 / 0.45
the sum at 128 facts, replaced facts: new value 0.45, old value 0.44, another one 0.11</pre>
</details>

Each of the three is bad at something. What is it, and why?

<details>
<summary>Answer</summary>

- **The sum can't replace.** It reads the new value about half of the time, at every size up to 64. That isn't really a measurement: A and C lie in the matrix with the same weight, whatever the keys are, so between these two it's a toss-up. In a crowded memory a third value sometimes wins. That's why the share is below one half at 128 facts: 0.45 new, 0.44 old and 0.11 something else.
  But the sum is the best at keeping: 0.91 of the untouched facts at 64 facts, and 0.71 at 128.
- **The decay has to compromise.** A fast one replaces well and loses the rest. A slow one keeps the rest and mixes up old and new. The best compromise gets 0.84 on both sides at 32 facts.
- **The delta rule with step 1 does both, as long as there is room:** 0.98 and 0.96 at 32 facts. At 64 facts it keeps 0.77 of the untouched facts, the same as the decay and far behind the sum. At 128 it keeps 0.45, the least of the three. (The decay was tuned for every size, and the step of the delta rule wasn't. We come back to this after the quiz.)

So with step 1 the delta rule loses facts that nobody replaced. Why? That's the next exercise.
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

The delta rule never fades anything on purpose. Still, with step 1 it loses untouched facts that the sum keeps. Work out why:

1. A fact was written under the key $k$ and reads with strength 1. Now something else is written under another key $k'$. What is the strength of the first fact afterwards? (Only follow the first fact: set the new value to zero.)
2. If the keys are drawn independently and point in random directions in $d$ dimensions, $(k\cdot k')^2$ is $1/d$ on average. What is left on average after $m$ more writes?
3. What is left in the plain sum after $m$ more writes? And with a decay γ?
4. Which facts does the delta memory lose first?

<details>
<summary>Hint</summary>

The write changes the memory by $k'(0 - k'^\top S)^\top$. Read that change with $k$: how much of $k'$ does $k$ see, and how much of the first fact did $k'$ see?
</details>

<details>
<summary>Answer</summary>

1. The strength goes from 1 to $1-(k\cdot k')^2$. The overlap counts twice: once when $k'$ reads the old fact, once when $k$ reads the correction.
2. On average $(1-1/d)^m \approx e^{-m/d}$. After $d$ writes a bit more than a third is left. This is for random keys. If two keys are similar, one write can take away much more, and between orthogonal keys nothing is lost.
3. In the sum, all of it, always. With a decay, $\gamma^m$.
4. The oldest. So with step 1 the delta memory forgets, too. The speed is set by $d$, and it forgets only what overlaps with the new key. The fact under the same key has $k\cdot k'=1$ and goes completely. That's the overwrite.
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
## Can a sum learn to replace a fact?

So far the keys were random and we fixed the rule by hand. A trained model can choose its keys, its values and how strongly it writes. Maybe a plain sum can then replace facts, too?

It needs one thing first. You saw in Part 1 that a sum holds the same matrix whatever the order of the writes. So we give every write a **position**: the model sees whether it is the first write, the second, and so on.

The model is one block around a sum memory of 32 × 32 numbers. It learns its keys and values, and a **write strength** between 0 and 1 for every token. It trains for 1,500 steps on 4 to 64 facts, half of them written twice. `utils.overwrite_batch` makes the writes and then asks once for every fact. We train five seeds.

We test each model three times at 8 facts:

- as it is
- with the writes of the test sequences **shuffled**, after the right answers were fixed. Now nothing says which value is the latest. Even a perfect reader gets only half of the replaced facts, and still all of the untouched ones. Guessing gets 1/16 on both.
- with every write **equally loud**: we scale the vectors it writes to the same length

**Make a prediction first:** what share of the replaced facts does the trained sum get right at 8 facts, as it is? One half, or more?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_TRAINED, FIVE_SEEDS = (4, 8, 16, 32, 64), range(5)
test_batches = {n: utils.overwrite_batch(512, n, seed=10_000 + n) for n in N_TRAINED}


def train_five(name, mixer, n_layers=1, n_gates=1):
    """Five trained models with the same memory, one for each seed."""
    models = []
    for seed in tqdm(FIVE_SEEDS, desc=name, leave=False):
        model = utils.OverwriteLM(mixer, D_MODEL, seed, n_layers, n_gates)
        models.append(utils.train_overwrite_lm(model, seed=seed))
    return models


def replaced_and_untouched(model, batch, **kwargs):
    """The two scores of `replace_and_keep`, for a trained model."""
    with t.no_grad():
        right = model(batch, **kwargs).argmax(-1) == batch.answers
    return float(right[batch.updated].float().mean()), float(right[~batch.updated].float().mean())


overwrite_models = {"sum": train_five("sum", utils.sum_mixer)}

eight, eight_shuffled = test_batches[8], utils.shuffle_writes(test_batches[8])
scores, loudness = {"as it is": [], "writes shuffled": [], "equally loud": []}, []
for model in overwrite_models["sum"]:
    with t.no_grad():
        written = model.written(eight)  # (batch, writes, d): the write strength times the value
    length = written.norm(dim=-1, keepdim=True)
    scores["as it is"].append(replaced_and_untouched(model, eight))
    scores["writes shuffled"].append(replaced_and_untouched(model, eight_shuffled))
    scores["equally loud"].append(replaced_and_untouched(model, eight, written=written * length.mean() / length))
    loudness.append((length[:, -2].mean() / length[:, 0].mean()).item())  # the very last write is the extra fact

many = utils.overwrite_batch(4096, 8, seed=123)
between = utils.writes_between(many)[many.updated]  # how many writes lie between the two writes of a replaced fact
by_distance = []
for model in overwrite_models["sum"]:
    with t.no_grad():
        right = (model(many).argmax(-1) == many.answers)[many.updated].float()
    by_distance.append([right[(between >= low) & (between <= high)].mean().item() for low, high in ((0, 1), (2, 4), (5, 99))])

print("one layer of sum, 8 facts, median of five seeds     replaced   untouched")
for name, runs in scores.items():
    print(f"  {name:<48}{np.median(runs, 0)[0]:>10.2f}{np.median(runs, 0)[1]:>12.2f}")
print("length of the last fact's vector over the first one's, five seeds:", np.round(loudness, 1).tolist())
near, middle, far = np.median(by_distance, 0)
print(f"replaced facts by the number of writes between their two: 0 or 1 {near:.2f}, 2 to 4 {middle:.2f}, 5 or more {far:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">one layer of sum, 8 facts, median of five seeds     replaced   untouched
  as it is                                              0.77        0.93
  writes shuffled                                       0.48        0.93
  equally loud                                          0.53        0.97
length of the last fact's vector over the first one's, five seeds: [2.2, 2.1, 2.1, 2.2, 2.0]
replaced facts by the number of writes between their two: 0 or 1 0.62, 2 to 4 0.79, 5 or more 0.92</pre>
</details>

In this model a write sees only its own token. It can't know that red already holds an A. So how does the sum get well above one half?

<details>
<summary>Answer</summary>

By volume. The model sees the position of every write, and it has learned to write later facts louder: the last one is about twice as long as the first. So C drowns A. Make every write equally loud, and it's back at a toss-up (0.53).

The trick has a price, and it isn't sure to work. A late write is also louder than the facts nobody touched: with equally loud writes, the untouched facts go up from 0.93 to 0.97. And when the two red writes come close together, one is hardly louder than the other. With at most one write between them, the model is right in 0.62 of the cases, and with five or more in 0.92.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The delta rule, without a loop

Now the delta rule gets the same chance. Your `delta_memory` goes through the writes one after the other. A model that trains on whole sequences wants all reads at once, as in the parallel forms of Parts 1 and 2.

Here is the trick. Every write adds something along its own key, so a delta memory is a sum, too. It just writes other vectors than the values. Call them $u$. For the first three writes:

$$u_1 = \beta_1\, v_1$$
$$u_2 = \beta_2\,\big(v_2 - (k_2\cdot k_1)\,u_1\big)$$
$$u_3 = \beta_3\,\big(v_3 - (k_3\cdot k_1)\,u_1 - (k_3\cdot k_2)\,u_2\big)$$

$\beta$ is the write strength, the `step` of your `delta_memory`. The terms with a minus are what the memory says for the key before the write.

Look at which $u$ appear in which line: only earlier ones. Bring all of them to the left side, and you have a system of equations $Mu = \beta v$ with a **triangular** matrix $M$. `t.linalg.solve_triangular` solves it in one call. Once you have $u$, read it like any sum memory.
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
> You should spend up to 15-20 minutes on this exercise.
> ```

`q`, `k` and `v` have shape `(batch, seq, d)`, and all `q` and `k` have length 1. `write` has shape `(batch, seq, 1)` and holds $\beta$. Return what every position reads from the delta memory right after its own write, shape `(batch, seq, d)`.

1. Write down $M$ for the three writes above, as a 3 × 3 matrix. Then build it for any number of writes from the overlaps `k @ k.transpose(-1, -2)`.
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
## Five memories, one task

Your delta rule goes into the same model, trained in the same way. Three more rivals join. Each memory has 32 × 32 numbers:

- **sum + 1 gate**: before each write, the token also chooses a number between 0 and 1 that multiplies the whole memory. It can forget when it wants to, not at a fixed rate. (This is the idea of the matrix memory in [5.7] Griffin, xLSTM, Hyena and Hybrid Models.)
- **sum + 32 gates**: the same with one number for each of the 32 key channels. It can clear some rows of the memory and leave the others alone.
- **two layers of sum**: two of the sum models' blocks, one after the other, so two matrices instead of one

For comparison, we also run two memories **set by hand** at the same width, without any training: random 32-dimensional keys, once with the tuned decay of the race and once with the delta rule and step 1. The cell trains 20 models, so it takes a few minutes.

**Make a prediction first:** at 8 facts the sum got 0.77 of the replaced and 0.93 of the untouched facts. Which of the other four get above 0.95 on both?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

overwrite_models["sum + 1 gate"] = train_five("sum + 1 gate", utils.gated_mixer)
overwrite_models["sum + 32 gates"] = train_five("sum + 32 gates", utils.channel_gated_mixer, n_gates=D_MODEL)
overwrite_models["delta rule"] = train_five("delta rule", lambda q, k, v, write, keep: delta_mixer(q, k, v, write))
overwrite_models["two layers of sum"] = train_five("two layers of sum", utils.sum_mixer, n_layers=2)

by_hand = {"by hand: decay (tuned)": [], "by hand: delta rule": []}
for n in N_TRAINED:
    streams = [utils.fact_stream(n, D_MODEL, seed=i) for i in range(120)]
    by_hand["by hand: decay (tuned)"].append(replace_and_keep(decay_memory(best_decay(n, D_MODEL)), streams))
    by_hand["by hand: delta rule"].append(replace_and_keep(delta_memory, streams))

trained = {name: np.array([[replaced_and_untouched(model, test_batches[n]) for n in N_TRAINED] for model in runs]) for name, runs in overwrite_models.items()}
no_order = {name: np.median([replaced_and_untouched(model, eight_shuffled) for model in runs], 0) for name, runs in overwrite_models.items()}

print("parameters:", {name: sum(p.numel() for p in runs[0].parameters()) for name, runs in overwrite_models.items()})
print(f"{'replaced / untouched':<24}" + "".join(f"{str(n) + ' facts':>14}" for n in N_TRAINED) + f"{'8, shuffled':>14}" + "    (trained: median of five seeds)")
for name, runs in trained.items():
    print(f"{name:<24}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in np.median(runs, 0)) + f"{no_order[name][0]:>7.2f} /{no_order[name][1]:>5.2f}")
for name, pairs in by_hand.items():
    print(f"{name:<24}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in pairs))
print("the smaller of the two scores, lowest and highest of five seeds")
for name, runs in trained.items():
    print(f"{name:<24}" + "".join(f"{low:>9.2f}-{high:.2f}" for low, high in zip(runs.min(-1).min(0), runs.min(-1).max(0))))
utils.plot_replace_and_keep(trained, N_TRAINED, "Trained models: can a memory learn to replace one fact?", "facts in the memory", by_hand)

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
replaced / untouched           4 facts       8 facts      16 facts      32 facts      64 facts   8, shuffled    (trained: median of five seeds)
sum                        0.87 / 0.98   0.77 / 0.93   0.67 / 0.83   0.54 / 0.64   0.39 / 0.43   0.48 / 0.93
sum + 1 gate               0.86 / 0.98   0.75 / 0.93   0.66 / 0.84   0.55 / 0.64   0.41 / 0.43   0.48 / 0.93
sum + 32 gates             0.93 / 0.98   0.86 / 0.94   0.75 / 0.85   0.58 / 0.64   0.42 / 0.43   0.47 / 0.94
delta rule                 1.00 / 1.00   0.98 / 0.98   0.92 / 0.92   0.70 / 0.72   0.46 / 0.44   0.48 / 0.98
two layers of sum          0.98 / 1.00   0.93 / 0.97   0.83 / 0.90   0.64 / 0.70   0.45 / 0.47   0.49 / 0.97
by hand: decay (tuned)     0.94 / 1.00   0.89 / 0.97   0.81 / 0.87   0.73 / 0.79   0.59 / 0.65
by hand: delta rule        1.00 / 1.00   0.99 / 0.98   0.97 / 0.93   0.84 / 0.73   0.59 / 0.41
the smaller of the two scores, lowest and highest of five seeds
sum                          0.86-0.88     0.76-0.79     0.66-0.67     0.54-0.56     0.38-0.41
sum + 1 gate                 0.86-0.89     0.75-0.78     0.65-0.66     0.53-0.57     0.40-0.42
sum + 32 gates               0.60-0.94     0.60-0.87     0.54-0.75     0.49-0.60     0.39-0.43
delta rule                   0.99-1.00     0.98-0.98     0.91-0.92     0.68-0.73     0.42-0.44
two layers of sum            0.97-1.00     0.92-1.00     0.81-0.97     0.62-0.76     0.42-0.49</pre>
</details>

At 8 facts, only the delta rule is above 0.95 on both scores in every seed. The models with gates stay behind it. Have we shown that gates can't do the job? Look at the dashed lines before you answer.

<details>
<summary>Answer</summary>

No. We have shown that our training didn't get there.

A single gate that always picks the same number *is* a decay. Set by hand, a decay gets 0.89 of the replaced and 0.97 of the untouched facts at 8 facts. The trained models with one gate get 0.75 and 0.93, no better than the plain sum. Even those with 32 gates stay below it.
So either the training didn't find the good setting, or the model has no room for it, because each token has to fit its key, its value and its position into the same 32 numbers. We don't know which. And one of the five seeds with 32 gates got stuck: that's the lowest thin green line.

There is a reason to expect that gates have a harder job. 32 gates can clear the rows that red uses. But there are 256 possible keys and only 32 rows, so red has to share its rows with others, and clearing them hurts those, too. The delta rule removes what is stored along one direction, and that direction can be any key. This may explain a part of the gap. Our experiment doesn't show it.

With the writes shuffled, all five fall to about half on the replaced facts, as a perfect reader would. At 64 facts, twice as many as there are channels, all five are close together.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How do two sums do it?

One layer of sum gets 0.77 of the replaced facts at 8 facts, by writing later facts louder. Two layers get 0.93, and the best seed 1.00. A layer can't see what its own memory holds, and nobody told these models how to replace a fact. So what does the second layer add?

One thing is new. The layers run one after the other. When the second layer writes at red → C, it doesn't only see the word C. It also sees what the first layer has just read for red.

**Before you go on:** what could the second layer write there, so that C wins? Write down two ideas.

<details>
<summary>Three ideas to compare with yours</summary>

1. **Louder.** It notices that red has been written before, and writes C louder than usual.
2. **Louder for some.** It writes C louder, and how much depends on what the old value was.
3. **Take away.** It writes C and also something that counts against the old value.
</details>

The score can't tell such ideas apart, because each of them can give the right answer. We need an experiment for which they predict different things.

So we make a twin of each sequence. Only the first red write is different: red → F instead of red → A, with a value F that appears nowhere in the original. We run the twin and take out one single vector, the one its second layer writes at red → C. We put it into the original run, in place of the original vector. Everything else stays, so the original run never sees an F.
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
> You should spend up to 15 minutes on this exercise.
> ```

You get a `model`, a `batch` and `swap = utils.swap_old_value(batch)`. For this exercise you need two of its fields:

- `swap.batch`: the twins. In each sequence one fact's first value was changed.
- `swap.update` `(batch,)`: the position of that fact's second write (red → C)

And the model offers two calls:

- `model.written(batch)` returns what the last layer writes, shape `(batch, writes, d)`.
- `model(batch, written=vectors)` runs the model with `vectors` in place of what its last layer would write. It returns logits of shape `(batch, facts, 16)`, one row for each question.

Return the change in all logits, shape `(batch, facts, 16)`: with the transplant minus without it. Transplant only the vector at `swap.update`.

This works for every model with a sum memory, whatever its last layer writes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def transplant_update(model, batch, swap) -> Tensor:
    """Change in every logit at every question, after transplanting the twin's update vector into the original run."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = t.arange(len(swap.update))
    vectors = model.written(batch).clone()
    vectors[rows, swap.update] = model.written(swap.batch)[rows, swap.update]
    return model(batch, written=vectors) - model(batch)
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
<summary>Help - I get a shape error, or one more `batch` axis than I want</summary>

`x[:, position]` with a tensor of positions takes all of these positions from every sequence. To take one position from each, index the sequences with `t.arange(batch)`, too.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which old value was it?

We run your transplant on 2,048 sequences, each with its own F, and ask for red. Then we sort the sequences by F, and draw a map for each of the five trained models. The row is F, red's old value in the twin. The column is the value whose logit changes.
The 16 values are called a to p here. A dark red square means that the transplant pushes this value down, and a blue one that it pushes it up. Nothing is centred or rescaled: each square is a mean change in a logit.

**Make a prediction first:** what would the map look like if the second layer writes C louder than usual? If it writes C louder for some old values than for others? If it writes something against the old value?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

batch = utils.overwrite_batch(2048, 8, seed=77)
swap = utils.swap_old_value(batch)
rows, ask_red = t.arange(len(swap.query)), swap.query  # swap.query: which of the questions asks for red


def old_value_map(change):
    """Sort the sequences by F and average. `change` has shape (batch, 16), the map (16, 16)."""
    return np.stack([change[swap.other_old == f].mean(0).numpy() for f in range(utils.N_VALUES)])


maps = [old_value_map(transplant_update(model, batch, swap)[rows, ask_red]) for model in overwrite_models["two layers of sum"]]
on_diagonal = np.eye(utils.N_VALUES, dtype=bool)
print("change in the logits when we ask for red")
for seed, m in enumerate(maps):
    diagonal, rest = m[on_diagonal], m[~on_diagonal]
    print(f"  seed {seed}: on the diagonal {diagonal.mean():+.2f} ({diagonal.min():+.2f} to {diagonal.max():+.2f}), everywhere else {rest.mean():+.2f} ({rest.min():+.2f} to {rest.max():+.2f})")
utils.plot_old_value_maps(maps)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/old_value_maps.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">change in the logits when we ask for red
  seed 0: on the diagonal -2.20 (-2.54 to -1.85), everywhere else +0.16 (-0.36 to +0.80)
  seed 1: on the diagonal -1.88 (-2.26 to -1.61), everywhere else +0.13 (-0.53 to +0.90)
  seed 2: on the diagonal -2.39 (-2.85 to -2.13), everywhere else +0.15 (-0.49 to +0.98)
  seed 3: on the diagonal -2.89 (-3.25 to -2.68), everywhere else +0.19 (-0.54 to +1.00)
  seed 4: on the diagonal -1.99 (-2.26 to -1.40), everywhere else +0.13 (-0.33 to +0.74)</pre>
</details>

What do the maps say about your ideas?

<details>
<summary>Answer</summary>

- **Louder** means the same vector in both runs, so its map would be blank. The maps rule this out.
- **Take away** predicts a dark diagonal and little else. That's what all five maps show: -1.9 to -2.9 on average on the diagonal, and +0.1 to +0.2 everywhere else.
- **Louder for some** isn't ruled out yet. You may have expected rows in one colour. But a diagonal is possible, too, if how loud a write is depends on how its key and the old value fit together. We'll test this at the end of the part.

The original sequence never contained an F, and still F falls. So the vector carries something about the old value. In its own run, the original vector does the same to A.

You won't need to draw the map for one layer of sum. A write there sees only its own token, so the twin's vector is the same and the map is blank by construction.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the model use it?

A push of −2 on one logit: is that a lot? Now we go back to the original values. The twin's write was made for a red that held F, and in the original run red holds A. So we look at A and C, too, and at how far C is ahead of A before and after the transplant. If the lead is gone, the model answers A.

There's also a second control. This time the twin changes another fact, one that is never replaced, and red's old value stays A. We still move the write at red → C.
The other fact must be written before red → C, or it couldn't change anything there. We take the one that lies closest to red → A, so that both are equally old on average.

**Make a prediction first:** with its own write, the model gets red right in more than 9 of 10 sequences. How often with the twin's write?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

A, C, F_twin = batch.old[rows, ask_red], batch.answers[rows, ask_red], swap.other_old
other_fact = utils.swap_old_value(batch, change_untouched=True)
usable = other_fact.changed < swap.update  # sequences with an untouched fact before red → C


def by_value(logits):
    """Means over the sequences for A, C, F and the values that appear in neither sequence. `logits` has shape (batch, 16)."""
    return [logits[rows, A].mean().item(), logits[rows, C].mean().item(), logits[rows, F_twin].mean().item(), logits[swap.neither].mean().item()]


def lead_and_score(logits):
    """How far C is ahead of A, and how often the answer is C."""
    return (logits[rows, C] - logits[rows, A]).mean().item(), (logits.argmax(-1) == C).float().mean().item()


at_red, at_untouched, lead = [], [], []
print("change in the logits, asked for red            |  C ahead of A        |  C is the answer     |  F, if the twin changes")
print("          A       C       F     neither value  |  before     after    |  before     after    |  another fact")
for seed, model in enumerate(overwrite_models["two layers of sum"]):
    change = transplant_update(model, batch, swap)
    with t.no_grad():
        intact = model(batch)[rows, ask_red]
    at_red.append(by_value(change[rows, ask_red]))
    at_untouched.append(by_value(change[~batch.updated].view(len(rows), -1, utils.N_VALUES).mean(1)))
    (lead_before, right_before), (lead_after, right_after) = lead_and_score(intact), lead_and_score(intact + change[rows, ask_red])
    lead.append((lead_before, lead_after))
    control = transplant_update(model, batch, other_fact)[rows, ask_red, F_twin][usable].mean().item()
    a, new, f, neither = at_red[-1]
    print(f"seed {seed} {a:>+6.2f}  {new:>+6.2f}  {f:>+6.2f}  {neither:>+9.2f}       |{lead_before:>8.2f}{lead_after:>10.2f}    |{right_before:>8.2f}{right_after:>10.2f}    |{control:>+9.2f}")
with t.no_grad():
    one_layer = np.median([lead_and_score(model(batch)[rows, ask_red]) for model in overwrite_models["sum"]], 0)
age_red, age_other = ((swap.update - x.changed)[usable].float().mean() for x in (swap, other_fact))
print(f"the other fact: {usable.sum()} of {len(rows)} sequences have one, changed {age_other:.1f} writes before red → C on average (red → A: {age_red:.1f})")
print(f"one layer of sum, for comparison: C is {one_layer[0]:.2f} ahead of A, and the answer in {one_layer[1]:.2f} of the sequences (median of five seeds)")
names = ["A\nred's old value", "C\nred's new value", "F\nred's old value\nin the twin", "values in\nneither sequence"]
utils.plot_transplant(np.array(at_red), np.array(at_untouched), names, np.array(lead), one_layer[0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transplanted_write.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">change in the logits, asked for red            |  C ahead of A        |  C is the answer     |  F, if the twin changes
          A       C       F     neither value  |  before     after    |  before     after    |  another fact
seed 0  +1.51   -0.68   -2.20      +0.13       |    3.97      1.78    |    0.93      0.79    |    +0.04
seed 1  +1.35   -0.53   -1.88      +0.10       |    3.70      1.81    |    0.93      0.79    |    +0.01
seed 2  +1.59   -0.78   -2.39      +0.14       |    3.98      1.61    |    0.93      0.76    |    +0.02
seed 3  +2.50   -1.40   -2.89      +0.11       |    5.14      1.24    |    1.00      0.83    |    -0.13
seed 4  +1.87   -0.85   -1.99      +0.08       |    4.34      1.62    |    0.96      0.83    |    -0.04
the other fact: 1910 of 2048 sequences have one, changed 4.5 writes before red → C on average (red → A: 4.5)
one layer of sum, for comparison: C is 1.72 ahead of A, and the answer in 0.78 of the sequences (median of five seeds)</pre>
</details>

With the twin's write, does the model fall back to a toss-up between A and C?

<details>
<summary>Answer</summary>

No, but it loses a lot. C's lead was between 3.7 and 5.1, and now it is between 1.2 and 1.8, so half of it or more is gone. Two things happen at once: A comes back up by 1.4 to 2.5, and C falls by 0.5 to 1.4. The share of right answers was 0.93 or more, and now it is between 0.76 and 0.83.

What remains is about the lead that one layer of sum has (1.7, and right in 0.78 of the sequences), and that one can only write some facts louder than others.

The controls: at facts that nobody touched, F moves by -0.3 to +0.1, so the push sits under red's key. And if the twin changes another fact that is just as old, F moves by at most 0.13. So the write reacts to red's old value, and not to any value the model has seen before.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How much of A does it offset, and in which memory?

A logit is a sum. If we keep the scale of each layer norm as it is in this run, every write adds its own part to it. (This is the direct logit attribution of [1.2] Intro to Mech Interp.) So we can read off what each of the two red writes adds to the logits of A and C, in each of the two memories. All numbers are relative to the values that don't appear in the sequence.

As a control, we also **hide the first read**: during the writes, the second layer doesn't get to see what the first one read. The questions are left alone.

**Make a prediction first:** a delta rule with step 1 takes out all of A. Look for the push of red → C on A in the last column. Will it offset all that red → A brought in?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

two_layers = overwrite_models["two layers of sum"]
pushes = np.array([model.pushes(batch, swap) for model in two_layers])  # (models, layers, [red → A, red → C], [logit of A, logit of C])
pushes_hidden = np.array([model.pushes(batch, swap, hide_first_read=True) for model in two_layers])
pushes_one = np.array([model.pushes(batch, swap) for model in overwrite_models["sum"]])

print(f"{'':<26}{'first memory':^26}|{'second memory':^40}")
print(f"{'':<26}{'red → A':>12}{'red → C':>12}  |{'red → A':>12}{'red → C':>12}{'red → C':>14}")
print(f"{'':<26}{'on A':>12}{'on C':>12}  |{'on A':>12}{'on C':>12}{'on A':>14}")
for seed in FIVE_SEEDS:
    first, second = pushes[seed]
    print(f"{f'seed {seed}':<26}{first[0, 0]:>+12.1f}{first[1, 1]:>+12.1f}  |{second[0, 0]:>+12.1f}{second[1, 1]:>+12.1f}{second[1, 0]:>+14.2f}")
print("red → C on A with the first read hidden:", " ".join(f"{x:+.2f}" for x in pushes_hidden[:, 1, 1, 0]))
print("red → C on A in one layer of sum:       ", " ".join(f"{x:+.2f}" for x in pushes_one[:, 0, 1, 0]))
print("red → A on A in the second memory, first read hidden:", " ".join(f"{x:+.1f}" for x in pushes_hidden[:, 1, 0, 0]))
print("red → C on A, as a share of what red → A adds to A:", " ".join(f"{-p[1, 1, 0] / p[:, 0, 0].sum():.0%}" for p in pushes))
intact, hidden = (np.median([replaced_and_untouched(model, eight, hide_first_read=hide) for model in two_layers], 0) for hide in (False, True))
print(f"8 facts, replaced / untouched: {intact[0]:.2f} / {intact[1]:.2f}, with the first read hidden {hidden[0]:.2f} / {hidden[1]:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                 first memory       |             second memory              
                               red → A     red → C  |     red → A     red → C       red → C
                                  on A        on C  |        on A        on C          on A
seed 0                           +12.4       +13.1  |        -1.2        -0.5         -2.25
seed 1                           +11.6       +12.4  |        -0.9        -0.1         -1.90
seed 2                           +12.5       +13.3  |        -1.4        -0.8         -2.43
seed 3                            +2.7        +2.9  |        +5.9        +7.3         -3.76
seed 4                            +5.4        +5.8  |        +2.6        +4.3         -2.51
red → C on A with the first read hidden: -0.01 -0.00 -0.03 -0.01 -0.02
red → C on A in one layer of sum:        -0.08 -0.07 -0.06 -0.07 -0.06
red → A on A in the second memory, first read hidden: +1.6 +2.2 +1.9 +6.1 +3.8
red → C on A, as a share of what red → A adds to A: 20% 18% 22% 44% 32%
8 facts, replaced / untouched: 0.93 / 0.97, with the first read hidden 0.57 / 0.95</pre>
</details>

Does red → C do the job of your delta rule? And compare seeds 0 to 2 with seeds 3 and 4: which memory holds the A that has to go?

<details>
<summary>Answer</summary>

**It does a part of the job.** In all five models red → C counts against A, by 1.9 to 3.8. That offsets 18% to 44% of what red → A adds to A's logit. A delta rule with step 1 would offset all of it. A part is enough, because C only has to be the largest.

This push needs the first read. If the second layer can't see it, the push is gone (-0.03 to 0.00), and in one layer of sum it never existed (-0.06 to -0.08). That tells us which path the information takes, and no more than that.

**And there are two different machines.**

- In seeds 0 to 2 the **first** memory holds the facts. A and C stand there almost level, at +12.4 and +13.1 in seed 0. The second memory holds corrections, and both of red's writes count against A.
  Why red → A, too? A read comes after the token's own write. So when the second layer writes at red → A, it already finds A in the first read. With the first read hidden, the same write counts **for** A (+1.6 to +2.2).
- In seeds 3 and 4 the **second** memory holds facts, too, with red → A at +5.9 and +2.6. There, red → C works against A in the same memory that it is written to. That's closer to what your delta rule does.

The data and the training are the same, and the scores are similar. With one seed we would have seen one of the two, and told you that this is how it works.

**The last line** has a surprise as well. Without the first read, the two layers get 0.57 of the replaced facts, less than the 0.77 of one layer alone. One layer had only its volume to win with, so it learned to use it. The two-layer models rely on the correction. Their first memory holds C hardly louder than A, and without the correction not much more than a toss-up is left.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One last doubt: direction or strength?

A vector has a direction and a length, and the twin's vector can differ from the original one in both. So idea 2 is still alive: maybe the direction says the same whatever the old value was, and only the **length** depends on it.

Could that draw a diagonal? It can. `utils.strength_only_write` is a write that we built by hand. Its direction never depends on the old value. Its strength does, and in another way for every sequence. You'll see its map in the first row of the figure.

So we take the twin's vector apart and make two more transplants:

- **only its direction**, at the length of the original vector
- **only its length**: the original vector, scaled to the length of the twin's

The write built by hand goes through the same test. We know the answer there, so it tells us whether the test works.

**Make a prediction first:** in the trained models, which of the two pushes F down: the direction, the length, or a bit of both?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def three_transplants(own, twin):
    """The twin's vector, its direction at our own length, and our own direction at its length. All (batch, d)."""
    own_length, twin_length = own.norm(dim=-1, keepdim=True), twin.norm(dim=-1, keepdim=True)
    return {"the whole vector": twin, "only its direction": twin / twin_length * own_length, "only its length": own / own_length * twin_length}


def take_apart(name, logits_with, own, twin):
    """Print and return what the three transplants do. `logits_with` turns the vectors at red → C into the logits at red."""
    before = logits_with(own)
    after = {part: logits_with(vectors) for part, vectors in three_transplants(own, twin).items()}
    pushes_on_F = "".join(f"{(x - before)[rows, F_twin].mean():>+10.2f}" for x in after.values())
    leads, scores = zip(*(lead_and_score(x) for x in (before, *after.values())))
    print(f"{name:<14}{pushes_on_F}  |" + "".join(f"{x:>10.2f}" for x in leads) + "  |" + "".join(f"{x:>10.2f}" for x in scores))
    return [old_value_map(x - before) for x in after.values()]


@t.no_grad()
def logits_at_red(model, vectors):
    """The logits at red, with `vectors` written at red → C and everything else as it is."""
    written = model.written(batch).clone()
    written[rows, swap.update] = vectors
    return model(batch, written=written)[rows, ask_red]


print(f"{'':<14}{'change in the logit of F':>30}  |{'C ahead of A':>40}  |{'C is the answer':>40}")
three = f"{'whole':>10}{'direction':>10}{'length':>10}"
print(f"{'':<14}{three}  |{'before':>10}{three}  |{'before':>10}{three}")
own, twin, readout = utils.strength_only_write(batch, swap)
by_hand_maps = take_apart("built by hand", readout, own, twin)
split_maps, length_ratios = [], []
for seed, model in enumerate(two_layers):
    with t.no_grad():
        own, twin = (model.written(x)[rows, swap.update] for x in (batch, swap.batch))
    split_maps.append(take_apart(f"seed {seed}", lambda vectors: logits_at_red(model, vectors), own, twin))
    length_ratios.append(np.quantile((twin.norm(dim=-1) / own.norm(dim=-1)).numpy(), (0.05, 0.95)))
print("length of the twin's vector over the original one's, middle 90% of the sequences:", ", ".join(f"{low:.2f} to {high:.2f}" for low, high in length_ratios))
utils.plot_split_maps({"built by hand": by_hand_maps, "five trained models, mean": list(np.mean(split_maps, 0))}, list(three_transplants(own, twin)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/direction_or_strength.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                    change in the logit of F  |                            C ahead of A  |                         C is the answer
                   whole direction    length  |    before     whole direction    length  |    before     whole direction    length
built by hand      -2.45     +0.00     -2.45  |      8.88      6.20      8.88      6.20  |      1.00      0.75      1.00      0.75
seed 0             -2.20     -2.20     -0.00  |      3.97      1.78      1.78      3.97  |      0.93      0.79      0.79      0.93
seed 1             -1.88     -1.88     +0.00  |      3.70      1.81      1.81      3.70  |      0.93      0.79      0.79      0.92
seed 2             -2.39     -2.39     +0.00  |      3.98      1.61      1.60      3.98  |      0.93      0.76      0.76      0.93
seed 3             -2.89     -2.89     -0.00  |      5.14      1.24      1.25      5.14  |      1.00      0.83      0.83      1.00
seed 4             -1.99     -2.00     -0.01  |      4.34      1.62      1.70      4.20  |      0.96      0.83      0.84      0.96
length of the twin's vector over the original one's, middle 90% of the sequences: 0.85 to 1.18, 0.78 to 1.30, 0.86 to 1.18, 0.95 to 1.06, 0.72 to 1.39</pre>
</details>

So does the vector point against the old value, or is it only a matter of volume?

<details>
<summary>Answer</summary>

**It points against the old value.** With only the twin's direction, F falls just as far as with the whole vector, in all five models, and C loses the same part of its lead. With only the twin's length, F stays where it is, and C's lead drops by at most 0.14. For the write built by hand it's the other way round, so the test can tell the two apart.

So idea 3 is right for these models. The lengths do differ: in the most spread-out model, the middle 90% of the ratios go from 0.72 to 1.39. But that makes no difference to F's logit, on average over the sequences.

What we still don't know is **how** the second layer turns the A that it finds in the first read into a push against A.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

| What we claim | What shows it |
|---|---|
| A sum keeps facts but can't replace one. A decay buys one with the other. The delta rule with step 1 does both until the memory gets crowded. | The race at 32 facts: 0.48 / 0.99, 0.84 / 0.84 and 0.98 / 0.96. At 128 facts the delta rule with step 1 keeps the least. |
| With step 1, every other write takes $1/d$ of an untouched fact, on average over random keys. | After 64 writes with $d = 64$, 0.37 is left. The formula says 0.36. |
| A trained sum replaces facts by writing the later ones louder. | At 8 facts it gets 0.77 of the replaced ones, and 0.53 if all writes are equally loud. |
| With our training, only the delta rule gets both kinds of facts right in every seed. This doesn't show that gates can't. | 0.98 of the replaced facts at 8 facts, against 0.75 with one gate and 0.86 with 32. A decay set by hand gets 0.89. |
| Two layers of sum learn to write against the old value. This offsets 18% to 44% of what the old write adds to its logit, and not all of it. | The diagonal in five of five maps. It stays if only the direction of the vector is moved, and it's gone if only the length is. |

The delta rule isn't only a toy. In the released Qwen3.5-0.8B, 18 of the 24 layers use it (they are called `linear_attention` in its [configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/main/config.json)). Each head also has a gate that lets its whole memory fade.
And to train it without a loop, the `transformers` library calls `solve_triangular`, as you did.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Inside an RWKV-4 block
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which of these memories is inside a real model? RWKV-4 is a released language model with a memory of fixed size. It has no delta rule and no gate that clears the memory. What it has is a fade, as in Part 2, with its own speed in every channel. In this part you build its block, load the released 169M weights and read off these speeds.

RWKV's memory is a running weighted average, as in Part 1, but kept in each **channel** on its own. A write with the key $k$ gets the weight $e^k$, so a token can also write louder than the others, as the trained sums of Part 4 do.
There are no queries: every token simply reads the average. The current token gets an extra bonus $u$, which can make a channel listen more to the present or more to the past.

For one channel with decay $d$, let $a$ and $b$ be the upper and the lower sum of the average over the past. At token $t$:

- **read** $(a+e^{u+k_t}v_t)\,/\,(b+e^{u+k_t})$
- **then update** $a\leftarrow d\,a+e^{k_t}v_t$ and $b\leftarrow d\,b+e^{k_t}$

The bonus counts only in the read. It isn't stored.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two of the pieces are one-liners, so here they are.

The **token shift** `time_mix` mixes every token with the one before it, separately in each channel. The first token has no predecessor and gets zeros. RWKV learns different mixes for its keys, values and gates.

**Channel mixing** `rwkv_channel_mix` is RWKV's MLP: expand, apply a ReLU, square, project back, and multiply by a sigmoid gate that RWKV calls the *receptance*. It works on each token alone. `xk` and `xr` are inputs that were already shifted.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def time_mix(x, mix):
    """mix * this token + (1 - mix) * the token before. x has shape (time, channel)."""
    previous = np.concatenate([np.zeros_like(x[:1]), x[:-1]], axis=0)
    return mix * x + (1 - mix) * previous


def rwkv_channel_mix(xk, xr, Wk, Wv, Wr):
    """Squared-ReLU expansion with a sigmoid gate. Wk is (model, hidden), Wv (hidden, model), Wr (model, model)."""
    gate = 1 / (1 + np.exp(-(xr @ Wr)))
    return gate * (np.maximum(xk @ Wk, 0) ** 2 @ Wv)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rwkv_wkv`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Compute this average for every token and every channel. `keys` and `values` have shape `(time, channel)`. `decay` and `bonus` are numbers, or vectors with one entry for each channel. Return shape `(time, channel)`.

There's one catch. Keys can be large, and $e^{1000}$ doesn't fit into a float. The average itself is harmless, because $a/b$ doesn't change if you divide both by the same number. So store $a$ and $b$ divided by $e^p$, and keep the **log scale** $p$ next to them. Start with $a=b=0$ and $p=-\infty$.

- For the read, the largest exponent is $\max(p,\;u+k_t)$. Divide everything by $e$ to this power before you add.
- For the update it is $\max(p+\log d,\;k_t)$, and that becomes the new $p$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rwkv_wkv(keys, values, decay, bonus):
    """RWKV-4's weighted average over the past and the current token, without overflow."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    log_decay = np.log(decay)
    a, b, p = np.zeros(values.shape[1]), np.zeros(values.shape[1]), np.full(values.shape[1], -np.inf)
    outputs = []
    for key, value in zip(keys, values):
        top = np.maximum(p, bonus + key)
        past, now = np.exp(p - top), np.exp(bonus + key - top)
        outputs.append((past * a + now * value) / (past * b + now))
        top = np.maximum(p + log_decay, key)
        past, now = np.exp(p + log_decay - top), np.exp(key - top)
        a, b, p = past * a + now * value, past * b + now, top
    return np.array(outputs)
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

In both steps two things are added: the past, whose true size is $e^p$ times what you stored, and the current token. After dividing by the largest one, each gets a factor of at most 1. What are the two factors in the read?
</details>

<details>
<summary>Help - do I need a special case for the first token?</summary>

No. `np.exp(-np.inf)` is 0, so the empty past drops out on its own.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does the bonus do?

One channel with decay 0.8 and five tokens. All keys are 0, the first value is 1, the last one is 2, and the others are 0. We run it with a bonus of 0 and of 2.

**Make a prediction first:** with which bonus is the read at tokens 1 to 3 closer to zero?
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
<summary>Answer</summary>

With bonus 2. The current token then has the weight $e^2$, about 7.4 times as much as without a bonus, so the zeros at tokens 1 to 3 push the first value aside, and the 2 at the last token shows at once. At token 0 both curves agree, because there is no past to compete with. The memory itself is the same in both runs: the bonus changes only what is read.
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
> You should spend up to 15 minutes on this exercise.
> ```

Now put the block together. It has two halves, and each one adds its result to the stream `x`, which has shape `(time, model)`.

**Time mixing.** Normalise the stream. Make keys, values and gates from it, each with its own token shift and its own matrix: `mix_k` and `K`, `mix_v` and `V`, `mix_r` and `R`. The gate goes through a sigmoid. Multiply it with the result of `rwkv_wkv`, apply the matrix `O`, and add that to the stream.

**Channel mixing.** Normalise the new stream. Shift it in two ways, with `mix_ck` and `mix_cr`, and pass both to `rwkv_channel_mix`, together with `CK`, `CV` and `CR`. Add the result.

`weights` is a dictionary with these names, and with `decay` and `bonus`. Matrices multiply from the right, as in `x @ W`. The layer norm works on the last axis, with epsilon `1e-5`. Its scale and shift are `ln1_w` and `ln1_b` in the first half, and `ln2_w` and `ln2_b` in the second. If they are missing, use 1 and 0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rwkv_block(x, weights):
    """One RWKV-4 block: time mixing, then channel mixing, each added to the stream."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    w = weights

    def norm(x, scale, shift):
        centred = x - x.mean(-1, keepdims=True)
        return centred / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * w.get(scale, 1.0) + w.get(shift, 0.0)

    z = norm(x, "ln1_w", "ln1_b")
    keys, values = time_mix(z, w["mix_k"]) @ w["K"], time_mix(z, w["mix_v"]) @ w["V"]
    gate = 1 / (1 + np.exp(-(time_mix(z, w["mix_r"]) @ w["R"])))
    x = x + (gate * rwkv_wkv(keys, values, w["decay"], w["bonus"])) @ w["O"]

    z = norm(x, "ln2_w", "ln2_b")
    return x + rwkv_channel_mix(time_mix(z, w["mix_ck"]), time_mix(z, w["mix_cr"]), w["CK"], w["CV"], w["CR"])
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

Which stream does the second layer norm see: the input of the block, or the stream after time mixing?
</details>

<details>
<summary>Help - the test fails, and I don't know in which half</summary>

Set `O` to zeros, and time mixing must add nothing. Set `CV` to zeros, and channel mixing must add nothing. With both, the block returns its input.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The released RWKV-4 169M checkpoint stores each block's parameters under Hugging Face names. `load_rwkv4_block(state_dict, layer)` translates them into the dictionary that your `rwkv_block` takes:

| `rwkv_block` | checkpoint, under `rwkv.blocks.{layer}.` |
| --- | --- |
| `mix_k`, `mix_v`, `mix_r` | `attention.time_mix_key`, `attention.time_mix_value`, `attention.time_mix_receptance` |
| `decay`, `bonus` | `attention.time_decay` (the raw parameter $w$: the decay is $\exp(-\exp(w))$), `attention.time_first` |
| `K`, `V`, `R`, `O` | `attention.key.weight`, `.value.weight`, `.receptance.weight`, `.output.weight` |
| `mix_ck`, `mix_cr` | `feed_forward.time_mix_key`, `feed_forward.time_mix_receptance` |
| `CK`, `CV`, `CR` | `feed_forward.key.weight`, `.value.weight`, `.receptance.weight` |
| `ln1_w`, `ln1_b`, `ln2_w`, `ln2_b` | `ln1.weight`, `ln1.bias`, `ln2.weight`, `ln2.bias` |

Two things to know: a PyTorch `Linear` computes `x @ W.T`, and your block computes `x @ W`, so the matrices come back transposed. And the decay isn't stored as such, but as $w$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def load_rwkv4_block(state_dict, layer):
    """One block of the released checkpoint, as the dictionary that rwkv_block takes (float64 NumPy)."""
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

Your float64 NumPy block and the released model's block differ by at most 2.2e-4 on activations of size 200 to 550, a relative difference of about 4e-7. That is the rounding of `transformers`' float32 arithmetic, not a different computation.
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

How far back does a channel remember? Write `channel_memory_horizon(time_decay, remaining=0.01)`. For each channel it returns the smallest whole number of tokens after which at most the share `remaining` of a write is left. You get RWKV's raw parameter $w$, so after $n$ tokens a write has faded to $d^n=\exp(-n\,e^w)$.

It's the `decay_horizon` of Part 2, with one trap. For a very slow decay, $d=\exp(-e^w)$ is rounded to exactly 1, and the horizon would come out infinite. So don't compute $d$.

Raise a `ValueError` if `remaining` isn't strictly between 0 and 1.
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

Write down $d^n\le$ `remaining` with the formula above, and take the logarithm of both sides. What happens to the inequality when you divide by a negative number?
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
## Summary of 5️⃣

- The RWKV-4 block is a token shift, a numerically stable weighted average (WKV) with a current-token bonus, a receptance gate, and a squared-ReLU channel mix. Your NumPy block differs from the released model's blocks 1 to 4 by at most 2.2e-4 (a relative 4e-7).
- The checkpoint's raw decay parameter is $w$ with $d=\exp(-\exp(w))$. Computing horizons from $w$ directly avoids losing the decay rate when $d$ itself rounds to 1.
- The median channel's weight reaches 1% much later in the final layers than in layer 0. The very longest horizon in the printed rows belongs to layer 0.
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

**The measures.** Questions 1 and 2 are about **accuracy on the twelve overwrite episodes** of Part 2 (a number from 0 to 1). Question 3 is about **recall at the queries**, as in Part 3, averaged over seeds 0, 1 and 2. Question 4 is about the **replaced facts** in Part 4's race between hand-set memories. Question 5 is a number of tokens.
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

**From the lesson.** With γ = 0.5, the old red write counts a quarter as much as the new one (it's two writes older, and γ² = 0.25). Retention answered 12 of 12.

**This question changes.** You switch the decay off, and keep the twelve episodes and the first-index tie rule.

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

**This question changes.** You double the model's width. The memory is then 64 × 64, with four times as many numbers. The recall is averaged over seeds 0, 1 and 2.

```diff
- model = utils.TinyRecallLM(mixer, 32, seed)
+ model = utils.TinyRecallLM(mixer, 64, seed)     # linear attention, tested at 64 pairs
```

Its recall at 64 pairs is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.5 | 0.5 to 0.65 | 0.65 to 0.85 | 0.85 or more |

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

## Q5. Half of a write &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** For each RWKV channel, you computed after how many tokens 1% of a write is left. In layer 9 the median channel needed 501 tokens.

**This question changes.** You ask when **half** of the write is left instead of 1%, and you ask it of layer 8, which we didn't print.

```diff
- np.median(channel_memory_horizon(state_dict["rwkv.blocks.9.attention.time_decay"].numpy()))
+ np.median(channel_memory_horizon(state_dict["rwkv.blocks.8.attention.time_decay"].numpy(), remaining=0.5))
```

The median over the layer's 768 channels, in tokens, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 100 | 100 to 200 | 200 to 300 | 300 to 400 | 400 or more |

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
        "Q5": Interval("a", points=3),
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

**The mental model.** Part 2's result: retention gets the newest red write right whenever it weights it above the old one, and any γ below 1 does: the new write has weight 1 and the old one γ² = 0.81, and the blue write has no overlap with a red query. The decay only has to be present, not strong.

If you chose d or lower, you expected a slow decay to let the old write compete.
</details>

<details>
<summary>Reveal - Q2: no decay at all</summary>

| run | accuracy on the twelve episodes |
| --- | --- |
| retention, γ = 1.0 | 0.500 (6 of 12) |
| kernel average (Part 2) | 0.500 |

**Answer: b.** With no decay, retention answers 6 of 12, the same as the kernel average.

**The mental model.** Without a decay the old and the new red write have equal weight, the readout is a tie between their values, and `argmax` picks the lower index: right when the new value sorts first, wrong when the old one does, which is half of the ordered pairs.
Part 2's try-it cell showed this tie for one episode.

If you chose c or higher, you took retention itself to prefer recent writes; it's the decay that does.
</details>

<details>
<summary>Reveal - Q3: a bigger memory</summary>

| linear attention, seeds 0, 1, 2 | recall at 64 pairs | mean |
| --- | --- | --- |
| d = 32 (your run's setting) | 0.455 to 0.524 | 0.484 |
| d = 64 | 0.802, 0.796, 0.789 | 0.796 |

**Answer: d.** Doubling the memory takes linear attention at 64 pairs from 0.484 to 0.796.

**The mental model.** The figure's linear curve fell steadily as the memory filled up: 0.841 at 16 pairs, 0.694 at 32 and 0.484 at 64. What counts for keeping keys apart is the number of directions, d, and not the number of entries, d². With twice as many directions, 64 pairs should be about as hard as 32 were before, or a bit easier: 0.796 against 0.694.
Part 3's try-it cell pointed the same way: with d = 16, recall at 64 pairs was 0.300.

If you chose e, you expected the memory to hold up to d pairs almost perfectly, and the d = 32 curve (0.694 at 32 pairs) already said it doesn't. If you chose c, you expected a small gain. The curve is steep here: at d = 32, going from 32 to 64 pairs costs 0.21, so doubling d should bring back about as much. If you chose b or a, you expected the size not to matter.
</details>

<details>
<summary>Reveal - Q4: half a step</summary>

| delta rule, 64 facts | replaced | untouched |
| --- | --- | --- |
| step 1 | 0.864 | 0.760 |
| step 0.5 | 0.920 | 0.897 |

**Answer: e.** Half a step is better, and on both kinds of facts.

**The mental model.** Follow red with step 0.5. The first write leaves 0.5 of A. The second one removes half of what is there and adds half of C: 0.25 of A and 0.5 of C. So C counts twice as much as A, like a decay that hits only red.
(That's red on its own. In the full memory, writes that overlap with red blur both numbers a little.) It's enough, because the answer is the largest value, not an exact one.
And each write now disturbs the other keys less. In your derivation, a fact loses only half as much with every other write.

So was the race in Part 4 fair? The decay was tuned for every number of facts, and the delta rule wasn't. With its step tuned on the same streams, it does better still: 0.91 / 0.92 at 64 facts with step 0.4, and 0.69 / 0.74 at 128 facts with step 0.2. (Tuned means that we took the step whose *smaller* score is best. That can cost a little on one side: at 64 facts, half a step had 0.92 on the replaced facts and 0.90 on the untouched ones, though on other streams.) In the race at 128 facts, the tuned decay had 0.62 / 0.64 and the sum 0.45 / 0.71.

If you chose b or c, you expected half a step to leave an even mix of A and C. If you chose d, you saw that C still wins, but not that a smaller step also makes less noise.
</details>

<details>
<summary>Reveal - Q5: half of a write</summary>

| layer 8, median channel | tokens |
| --- | --- |
| until 1% is left | 493 |
| until half is left | 74.5 |

**Answer: a.** The median channel of layer 8 has lost half of a write after about 75 tokens.

**The mental model.** A write fades by the same factor with every token, so it loses a lot early and then has a long tail. In your formula the number of tokens goes with $\log(\text{remaining})$, and $\log(0.5)/\log(0.01) = 0.15$. Layer 8 lies between two printed layers with medians of 252 and 501, and most late layers are near 500: 15% of that is about 75.

If you chose c, you thought of a straight line, with half of the write gone after half of the time. If you chose e, you expected the threshold not to matter much.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **Decay is what makes a memory prefer the recent** (Q1, Q2): with any γ below 1 retention answers all twelve overwrites, and with γ = 1 it ties, as the kernel average does (0.500).
- **A bigger memory holds more pairs** (Q3): 0.796 for a 64 × 64 memory against 0.484 for a 32 × 32 one at 64 pairs.
- **A write has to win, not to be exact** (Q4): with half a step the new value still counts about twice as much as the old one, and the other facts are disturbed less (0.920 and 0.897 against 0.864 and 0.760).
- **Fading isn't a straight line** (Q5): the median channel of layer 8 keeps 1% of a write for 493 tokens, but has lost half of it after 75.

## Try it yourself - reproduce one result

Seeds matter in this lesson, and three is not many. Train the softmax and linear models again with seeds 3, 4 and 5 and compare their recall at 64 pairs with Part 3's.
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

Every number in the reveals above comes from the next cell, which reuses the models of Part 3 and trains the three 64-wide linear models of Q3 (about 20 seconds). You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the answers written in the key above are still the ones these runs produce.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e a value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


def overwrite_accuracy(gamma: float) -> float:
    """Retention's accuracy on the twelve overwrite episodes of Part 2."""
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


def best_step(n_facts):
    """The step of the delta rule whose smaller score is best, chosen on the same streams as the decay in Part 4."""
    tuning = [utils.fact_stream(n_facts, D_KEY, seed=50_000 + i) for i in range(30)]
    return max(np.linspace(0.1, 1, 10), key=lambda step: min(replace_and_keep(lambda keys, values: delta_memory(keys, values, step), tuning)))


tuned_step = {}
for n in (64, 128):
    step, streams = best_step(n), [utils.fact_stream(n, D_KEY, seed=1000 * block + i) for block in range(3) for i in range(40)]  # the streams of the race
    tuned_step[n] = (step, *replace_and_keep(lambda keys, values: delta_memory(keys, values, step), streams))
layer_8 = state_dict["rwkv.blocks.8.attention.time_decay"].numpy()
q5, q5_one_percent = (float(np.median(channel_memory_horizon(layer_8, remaining))) for remaining in (0.5, 0.01))

print(f"Q1: retention, gamma 0.9, twelve episodes: {q1:.3f}")
print(f"Q2: retention, gamma 1.0, twelve episodes: {q2:.3f}   (kernel average: 0.500)")
print(f"Q3: linear, d = 64, 64 pairs, seeds 0 to 2: {np.round(q3_runs, 3).tolist()}  mean {q3:.3f}")
print(f"Q4: delta rule, 64 facts, replaced / untouched: step 0.5 {half_step[0]:.3f} / {half_step[1]:.3f}, step 1 {full_step[0]:.3f} / {full_step[1]:.3f}")
print("    delta rule with a tuned step, replaced / untouched, on the streams of the race:", ", ".join(f"{n} facts (step {step:.1f}) {a:.2f} / {b:.2f}" for n, (step, a, b) in tuned_step.items()))
print(f"Q5: RWKV-4 169M, layer 8, median channel: half of a write is left after {q5:.1f} tokens, 1% after {q5_one_percent:.0f}")
utils.plot_quiz_runs(
    {"Q1\nγ 0.9": q1, "Q2\nγ 1.0": q2, "Q3\nlinear d=64\n64 pairs": q3, "Q4\nstep 0.5\nreplaced": q4, "step 0.5\nuntouched": half_step[1], "step 1\nreplaced": full_step[0], "step 1\nuntouched": full_step[1]},
    "Accuracy in the quiz runs (Q5 is a number of tokens: see above)", "accuracy or recall", {"guessing among 4 letters": (1 / 4, 0, 1), "guessing among 16 values": (1 / utils.N_VALUES, 2, 6)},
)

# the written key must still be what these runs produce
assert letter(q1, [0.25, 0.5, 0.75, 0.99]) == quiz.questions["Q1"].key, "Q1 key has drifted"
assert letter(q2, [0.4, 0.6, 0.8, 0.95]) == quiz.questions["Q2"].key, "Q2 key has drifted"
assert letter(q3, [0.3, 0.5, 0.65, 0.85]) == quiz.questions["Q3"].key, "Q3 key has drifted"
assert letter(q4, [0.3, 0.45, 0.6, 0.88]) == quiz.questions["Q4"].key, "Q4 key has drifted"
assert letter(q5, [100, 200, 300, 400]) == quiz.questions["Q5"].key, "Q5 key has drifted"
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
    delta rule with a tuned step, replaced / untouched, on the streams of the race: 64 facts (step 0.4) 0.91 / 0.92, 128 facts (step 0.2) 0.69 / 0.74
Q5: RWKV-4 169M, layer 8, median channel: half of a write is left after 74.5 tokens, 1% after 493
The written key matches these runs.</pre>
</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each bar is one quiz run. Q1 and Q2 are accuracy on the twelve overwrite episodes: 1.000 with γ = 0.9 and 0.500 with γ = 1.0. Q3 is linear attention with a 64-dimensional memory at 64 pairs (0.796).
The four bars on the right belong to Q4, the delta rule at 64 facts: 0.920 of the replaced and 0.897 of the untouched facts with step 0.5, and 0.864 and 0.760 with step 1. The dotted lines are guessing: 0.25 among the four letters of Q1 and Q2, and 0.0625 among 16 values. Q5 is a number of tokens (74.5) and isn't in the figure.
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
- **One layer, one head, one decay.** Retention here has a single γ = 0.99 and no rotation; the real RetNet has several heads with different decays and a gated stack. RWKV's per-channel decays, which Part 5 reads, are exactly what this retention model lacks.
- **Recall is one task.** A fixed-size memory can be a good fit for other tasks (the state-tracking of 5.5) and a poor one for recall. Nothing here ranks the architectures as language models.
- **Part 4 is one small task.** The gates' gap to the delta rule holds for this training, and a decay set by hand beats the trained gates. We chose the learning rate after a first look at the results. With one three times smaller, the delta rule also wins at 8 and 16 facts, but at 64 facts it falls behind the models with gates.
  In the race with random keys, its lead over the tuned decay depends on how full the memory is. With step 1, its smaller score is ahead by 0.12 at 32 facts and by 0.02 at 64. At 128 facts the decay is ahead by 0.17.
- **The RWKV check covers four blocks of the released model.** We compared blocks 1 to 4 on a 16-token prompt, not the embedding, the first block's extra layer norm, the later blocks' rescaling, the output head or generation.
- **A horizon is a threshold on a coefficient, not a context length.** A large key can make an old write matter long after its weight has fallen below 1%.

## Anomaly hunt

Why is the shuffled-value control above chance (1/16) at 4 pairs, and why does it come down as the pairs go up? Work out what a model that reads the memory perfectly scores when the values are permuted among 4 pairs, then among 64.
Then change the **task**, not the seed: ask for the *first* value written under a key that is written twice. Predict which of the three models is hurt, before you run it.

**A released model.** Qwen3.5-0.8B has 18 layers with a gated delta rule and 6 with ordinary attention. We gave the base model lists of six facts with one change. It mostly repeated the newest value on the list, whatever we asked for, so there was nothing to explain.
Does a larger model, or one tuned to follow instructions, replace one fact and keep the others? And which of the two kinds of layers does it?

**Do the gates need rows of their own?** That's one possible reason for their gap in Part 4. If it's right, 32 gates should catch up with the delta rule when a task has only a handful of possible keys. `utils.N_KEYS` is 256. What else changes when you make it 16?

**Open questions.** What decides whether the second layer corrects the first memory or its own? Does linear attention with a larger feature map (more dimensions after the map, as in Based) hold more pairs at the same parameter count? Where does the recall of the real RWKV-4 169M give out on this task, with the pairs written as text?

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
