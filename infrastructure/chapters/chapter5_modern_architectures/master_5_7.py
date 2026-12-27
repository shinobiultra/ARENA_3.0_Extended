# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Gates decide how a recurrence remembers", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Scalar and matrix memories in xLSTM", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Long filters and the Hyena operator", "icon": "3-circle-fill", "subtitle": "(15%)"},
    {"title": "One write through five mechanisms", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "Train them on the same tasks", "icon": "5-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(5%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.7] Griffin, xLSTM, Hyena and Hybrid Models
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
A message writes a value at time zero. Eight tokens later, a query asks for it. What does a model still hold?
We sent one write through five memories and read what each returned. A Griffin recurrence (the RG-LRU) is down to 0.101 after 8 tokens, from 0.600 at the first: it decays by a factor of 0.8 each step.
A window-3 attention has dropped the write after lag 2 and returns 0. And a Hyena filter returns the write with the *wrong sign*: -0.396 at lag 7.

Then we trained six tiny models, about 90,000 parameters each, one per family, on two tasks: recall (give back the value stored under a key) and parity (is the number of 1s so far odd?). They trained on sequences up to 64 tokens long, and we tested them on up to 256.
Softmax attention, which keeps every key and value, still recalls 0.998 of the values at 256 tokens. The mLSTM, whose memory is a fixed matrix, falls from 1.000 to 0.505 there, and the RG-LRU model to 0.118, against 0.0625 for guessing. On parity, nothing holds on past 16 tokens.

In this section you will:

- build the gates of Griffin's recurrence, the scalar and matrix memories of xLSTM, and the long filters of Hyena, as small NumPy functions you can check by hand;
- see on one write which of them keep an old value, which forget it, and which reverse it;
- train all six families at the same size on recall and on parity, and test them at lengths they never saw: the signature result of the lesson, with a window-only model and a model with no mixing at all as controls on the same axes;
- find out what a hybrid of recurrence and local attention buys over its parts.

The first four parts are NumPy functions small enough to calculate by hand. In Part 5 the same equations become PyTorch models that train on a GPU in a few minutes, and the Bonus reads the decay parameters of the released RecurrentGemma-2B.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.1] Transformers from Scratch, [5.3] Mamba from Scratch, [5.5] State Tracking in SSMs and Transformers and [5.6] Linear Attention, RetNet and RWKV.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Gates decide how a recurrence remembers

A recurrence remembers by multiplying its old state by a number below one before it adds the new write. Griffin lets the model choose that number at every step. You'll build the gate and the recurrence, add local attention for comparison, and put them together as a Griffin block.

> ##### Learning Objectives
>
> - Implement the stable RG-LRU coefficients, one recurrence step, and the scan with resets
> - Implement sliding-window attention, and see where it forgets
> - Compose a Griffin recurrent block

### 2️⃣ Scalar and matrix memories in xLSTM

An LSTM keeps one number per channel. xLSTM keeps either a scalar with exponential gates and a normaliser, or a whole matrix that stores values under keys, the way linear attention does. You'll build both.

> ##### Learning Objectives
>
> - Implement the stabilised sLSTM step and scan, and check that a common shift in the gates cancels
> - Implement the mLSTM matrix memory in its recurrent and its parallel form
> - Explain why a signed normaliser needs a floor

### 3️⃣ Long filters and the Hyena operator

Hyena has no state to update. It convolves the sequence with a filter as long as the sequence, and the filter comes out of a small network, so it doesn't cost a parameter per lag. You'll build the convolution, the filter and the operator.

> ##### Learning Objectives
>
> - Implement the causal convolution with FFTs, and check it against the direct sum
> - Implement an implicit filter from positions, with a decay window
> - Implement the order-two Hyena operator

### 4️⃣ One write through five mechanisms

You'll compose a recurrence with local attention, then send the same single write through all of the mechanisms and compare what each returns at every lag.

> ##### Learning Objectives
>
> - Implement the hybrid stack, the retained fraction and a trace error
> - Compare five memory traces on one write, against a wrong-channel control and a reset control
> - Tell a trace that decays from one that reverses

### 5️⃣ Train them on the same tasks

The toys show what each memory could do. Now we train them. Six kinds of model of the same size learn recall and parity, and you'll test them at lengths longer than they trained on.

> ##### Learning Objectives
>
> - Implement a length sweep that scores a model only where there is an answer
> - Compare six families on recall and on parity at up to four times the training length
> - Read a hybrid's result against its two parts, and each model against two controls

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. Each changes one thing in something you built, and you predict the result before you see it.

> ##### Learning Objectives
>
> - Predict how a gate, a window and a filter decay change a trace or an accuracy
> - Name the result of this lesson that your prediction rests on
> - Find the place where your picture of "long memory" breaks

### ☆ Bonus

What this lesson doesn't show, an anomaly hunt, the decay parameters of the released RecurrentGemma-2B, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Parts 1 to 4 are NumPy and take seconds on a CPU. Part 5 trains 48 tiny models and wants a GPU: a full run of the notebook, quiz runs included, took 6 minutes 11 seconds on an RTX 5090 Laptop GPU with a 24-core Intel Core Ultra 9 285HX.
The Bonus reads about 100 kB of the gated google/recurrentgemma-2b checkpoint, so your Hugging Face token needs access to it; the rest of the lesson needs no download.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display
from tqdm.auto import tqdm

chapter = "chapter5_modern_architectures"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part7_griffin_xlstm_hyena.tests as tests
import part7_griffin_xlstm_hyena.utils as utils

MAIN = __name__ == "__main__"
device = t.device("cuda" if t.cuda.is_available() else "cpu")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # with the next line, GPU training gives the same numbers on every run
t.use_deterministic_algorithms(True, warn_only=True)
# Parts 1 to 4 are float64 NumPy on the CPU, so small analytic comparisons are exact; Part 5 trains PyTorch models on `device`.

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Gates decide how a recurrence remembers
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A recurrence is a running total that leaks. At every step the old state is multiplied by a number below one, and then the new input is added. If that number is 0.8, a write is worth 0.8 of itself one step later, 0.64 two steps later and 0.8⁸ = 0.17 after eight.
Griffin's recurrence, the Real-Gated Linear Recurrent Unit (RG-LRU), lets the model choose that number, per channel and per token, with a gate. Griffin then alternates these recurrent blocks with local attention, which only looks at the last few tokens, so the model never keeps a growing key-value cache.

The update is
$$h_t=a_t\odot h_{t-1}+\sqrt{1-a_t^2}\odot(i_t\odot x_t).$$
Here $a_t\in[0,1)$ is the recurrence coefficient, $i_t$ an input gate, and every vector has shape `(channel,)`. The square-root factor keeps the size of the state steady when the inputs are random: it is not a normalisation of the output.
A larger $a$ keeps more of the past but writes less of the present, so we'll always say whether a number is the raw state or a fraction of the first response.

The coefficient comes from $\log a_t=-c\,\operatorname{softplus}(\Lambda)\,\sigma(g_t)$ with $c=8$ in the paper, where $g_t$ is a learned gate and $\Lambda$ a learned parameter per channel: the softplus keeps the decay positive and the sigmoid keeps $a$ between 0 and 1.
A reset token zeroes the incoming carry, and the current input is still written.

We'll build the coefficient, one step, the scan with resets and the recurrent block, and a sliding-window attention for comparison.

**Make a prediction first:** with $a = 0.8$ and a single write at time 0, how much of the state is left after 8 steps, as a fraction of the state at the first step? And what will a window-3 attention return at lag 8?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rg_coefficients`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compute sigmoid of the recurrence-gate logits and stable softplus of the decay parameter, then exponentiate
their negative product. Preserve broadcasting over time and channels. Require positive c. Very positive decay
parameters must not overflow inside `log(1+exp(x))`; `np.logaddexp(0,x)` is the stable operation. The output
may round to zero or one at extreme logits, which the next step handles explicitly.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rg_coefficients(gate_logits, decay_parameter, c=8.0):
    """Stable RG-LRU recurrence coefficients in [0,1]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if c<=0:raise ValueError("Positive recurrence scale required")
    gate=np.exp(-np.logaddexp(0.,-np.asarray(gate_logits)))
    return np.exp(-c*np.logaddexp(0.,np.asarray(decay_parameter))*gate)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rg_coefficients(rg_coefficients)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

At zero logits sigmoid is one half and softplus is log 2, so the coefficient is exp(−4 log 2).

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_rg_coefficients passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rg_lru_step`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement the displayed equation. Reject recurrence coefficients outside `[0,1]`; allow the endpoints for analytic controls. The input gate multiplies the current input, not the previous state. With a=0 the state is the gated input; with a=1 it is exactly the old state. Use a nonnegative clipped radicand only to protect endpoint roundoff, not to disguise an invalid coefficient.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rg_lru_step(x, previous, a, input_gate):
    """One variance-scaled RG-LRU update with supplied gates."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a=np.asarray(a)
    if np.any((a<0)|(a>1)):raise ValueError("Invalid recurrence coefficient")
    return a*previous+np.sqrt(np.maximum(1-a*a,0))*input_gate*x
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rg_lru_step(rg_lru_step)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Check the gain on a fresh scalar write before tracing a long sequence. Dropping the square root changes that gain.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_rg_lru_step passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rg_lru_scan`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Inputs, coefficients and gates all broadcast to `(time,channel)`. Return every state; initialize with zeros. A true reset at time t clears the carry **before** writing x[t]. Copy reset handling into the scan rather than changing the coefficients, so the current-write gain retains its declared meaning.
Tests use a hand-expanded recurrence and a reset carrying a new nonzero write.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rg_lru_scan(x, coefficients, input_gates, resets=None):
    """Sequence update with explicit incoming-state resets."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x=np.asarray(x);a=np.broadcast_to(coefficients,x.shape);g=np.broadcast_to(input_gates,x.shape)
    resets=np.zeros(len(x),bool) if resets is None else np.asarray(resets,bool)
    h=np.zeros(x.shape[1]);out=[]
    for t in range(len(x)):
        if resets[t]:h=np.zeros_like(h)
        h=rg_lru_step(x[t],h,a[t],g[t]);out.append(h.copy())
    return np.asarray(out)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rg_lru_scan(rg_lru_scan)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A reset at a token with value two should still write 0.6×2. Resetting after the update would wrongly erase that token.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_rg_lru_scan passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `local_attention`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

For each t, include source indices `max(0,t-window+1)` through t. Return `(time,value)` outputs, with dot products scaled by square root of key width. Reject nonpositive windows. The current token counts toward the window size. Use stable softmax within the allowed slice, so future or expired entries never enter the denominator.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def local_attention(q, k, v, window):
    """Stable causal sliding-window softmax attention."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if type(window) is not int or window<1:raise ValueError("Positive integer window required")
    out=[]
    for t in range(len(q)):
        start=max(0,t-window+1)
        scores=q[t]@k[start:t+1].T/np.sqrt(q.shape[1])
        weights=np.exp(scores-scores.max());weights/=weights.sum()
        out.append(weights@v[start:t+1])
    return np.asarray(out)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_local_attention(local_attention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A window of two means current plus one preceding token, not two preceding tokens plus current.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_local_attention passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `griffin_recurrent_block`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Use `projected=x@W_in`, then a depthwise causal convolution of the projected channels with `conv_kernel` `(kernel_time,expanded_channel)`.
Feed the result through the RG-LRU scan. Gate its output by GELU of `x@W_gate`, project with W_out, and add x.
Use the tanh GELU approximation explicitly. This is the recurrent branch on its own: the full model also has RMSNorm, an MLP block and a stacking schedule, which Part 5's models add.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def griffin_recurrent_block(x, W_in, W_gate, W_out, conv_kernel, coefficients, input_gates):
    """A Griffin recurrent branch with given weights with residual addition."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    projected=x@W_in
    filtered=np.stack([np.convolve(projected[:,c],conv_kernel[:,c],mode="full")[:len(x)] for c in range(projected.shape[1])],axis=1)
    h=rg_lru_scan(filtered,coefficients,input_gates)
    z=x@W_gate
    gate=.5*z*(1+np.tanh(np.sqrt(2/np.pi)*(z+.044715*z**3)))
    return x+(gate*h)@W_out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_griffin_recurrent_block(griffin_recurrent_block)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The depthwise convolution does not mix channels. Zero output projection and zero GELU gate should each kill the branch independently.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_griffin_recurrent_block passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A carry is not the same thing as an attention window
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pulse = np.zeros((9, 2))
pulse[0, 0] = 1
rg = rg_lru_scan(pulse, 0.8, 1)
reset = rg_lru_scan(pulse, 0.8, 1, np.arange(9) > 0)
att = local_attention(np.zeros_like(pulse), np.zeros_like(pulse), pulse, 3)
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(rg[:, 0], marker="o", label="RG-LRU raw state")
ax.plot(att[:, 0], marker="s", label="uniform local attention, window 3")
ax.plot(reset[:, 0], linestyle="--", label="reset-every-gap control")
ax.set(
    xlabel="lag after the write",
    ylabel="readout of written channel",
    title="The same pulse reaches different memory mechanisms",
)
ax.legend()
fig.tight_layout()
plt.show()
print("RG first/final", rg[0, 0], rg[-1, 0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_5_7_01.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The RG write starts at 0.6 because of variance scaling, then decays by 0.8 each token. Local attention averages the pulse while it is in the window and returns zero once it expires. Resetting incoming carry makes the recurrence lose it immediately. The different initial gains matter; these raw curves are not a trained task-accuracy ranking.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- The RG-LRU keeps 0.8⁸ = 0.168 of its first response after 8 steps with a = 0.8. The write itself starts at 0.6, not 1, because of the variance scaling: raw state and retained fraction are different numbers.
- A window-3 attention returns the write for three positions and exactly 0 after that: its memory ends, while the recurrence's only fades.
- A reset clears the incoming carry before the write, so a reset token still writes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Scalar and matrix memories in xLSTM
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
An LSTM keeps one number per channel. xLSTM changes how that number is written and adds a second, bigger kind of memory.

The scalar sLSTM uses exponential input and forget gates and a normaliser:
$$c_t=f_tc_{t-1}+i_tz_t,\quad n_t=f_tn_{t-1}+i_t,\quad h_t=o_t c_t/n_t.$$
Read $c_t/n_t$ as a weighted average of every value written so far, where each write's weight is its input gate times the forget gates since. An exponential gate can make a new write outweigh all the old ones, which is how the memory *revises* itself.
Exponentials overflow, so we keep a stabiliser $m_t=\max(\log f_t+m_{t-1},\log i_t)$ and scale both $c$ and $n$ with it; the ratio doesn't change. The gates are supplied log weights here.

The mLSTM stores a value-by-key matrix $C_t=f_tC_{t-1}+i_tv_tk_t^\top$ and a key normaliser $n_t=f_tn_{t-1}+i_tk_t$. It reads with a query: $o_t C_tq_t/\max(|n_t^\top q_t|,1)$. This is a matrix memory like the one in [5.6], with a signed normaliser: keys can cancel, so the denominator has a floor of 1.
The keys are scaled by the square root of their width before they are written. Our matrix cores take gates that are already non-negative.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `slstm_step`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`state` is `(c,n,m)` in scaled units. Return `(hidden,new_state)`. Compute the new maximum log scale, transformed forget/input weights, then update c and n. Divide c by n where positive and multiply by the supplied output gate. Initialize the stabilizer to negative infinity in the scan.
A common additive shift of all sequence input log gates should not change the normalized hidden sequence.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def slstm_step(z, log_i, log_f, output_gate, state):
    """Stabilized scalar/vector sLSTM memory with a shared log scale."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    c,n,m=state
    next_m=np.maximum(log_f+m,log_i)
    f=np.exp(log_f+m-next_m);i=np.exp(log_i-next_m)
    next_c=f*c+i*z;next_n=f*n+i
    hidden=output_gate*np.divide(next_c,next_n,out=np.zeros_like(np.asarray(next_c,dtype=float)),where=next_n>0)
    return hidden,(next_c,next_n,next_m)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_slstm_step(slstm_step)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Store c and n in the same scaled units. Their ratio cancels the stabilizer; scaling only c corrupts the normalized memory.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_slstm_step passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `slstm_scan`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Broadcast log gates and output gates to the `(time,channel)` value array. Initialize c,n to zero and m to negative infinity. Return every hidden value, not the stabilizer. A direct finite-weight oracle enumerates all writes and their intervening forget products.
The fixture also shifts every input log gate by 900 to test numerical stability without changing the normalized answer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def slstm_scan(values, log_input, log_forget, output_gates=1.0):
    """Return normalized sLSTM memory at every time with supplied log gates."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    shape=values.shape;li=np.broadcast_to(log_input,shape);lf=np.broadcast_to(log_forget,shape);og=np.broadcast_to(output_gates,shape)
    state=(np.zeros(shape[1]),np.zeros(shape[1]),np.full(shape[1],-np.inf));out=[]
    for t in range(len(values)):
        h,state=slstm_step(values[t],li[t],lf[t],og[t],state);out.append(h.copy())
    return np.asarray(out)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_slstm_scan(slstm_scan)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Shifting every input weight by one common log constant rescales all writes together. It should cancel in the ratio.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_slstm_scan passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mlstm_step`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`q,k` are `(key_dim,)`, `v` `(value_dim,)`; C is `(value_dim,key_dim)` and n `(key_dim,)`. Divide k by `sqrt(key_dim)` before updating both C and n. Use supplied nonnegative activated input/forget gates, then return `(hidden,(C,n))`. Negative gates are invalid. The normalizer is `max(abs(n@q),1)`, not a positive-only sum or Euclidean norm.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mlstm_step(q, k, v, input_gate, forget_gate, output_gate, state):
    """mLSTM value-by-key memory with signed denominator floor."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if input_gate<0 or forget_gate<0:raise ValueError("Activated memory gates must be nonnegative")
    C,n=state;scaled_k=k/np.sqrt(len(k))
    C=forget_gate*C+input_gate*np.outer(v,scaled_k)
    n=forget_gate*n+input_gate*scaled_k
    return output_gate*(C@q)/max(abs(float(n@q)),1.),(C,n)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mlstm_step(mlstm_step)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The key scaling applies to the normalizer as well as the matrix. Use the cancellation fixture to protect the denominator convention.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_mlstm_step passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mlstm_scan`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return `(outputs,C,n)`. Broadcast scalar gates over time. The final state is necessary to continue decoding later. Keep memory shape value-by-key; using key-by-value can pass square one-dimensional tests but fail non-square fixtures. The gates here are small and finite, so this core needs no stabiliser.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mlstm_scan(q, k, v, input_gates, forget_gates):
    """Sequence mLSTM with supplied activated gates and unit output gate."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    T=len(q);ig=np.broadcast_to(input_gates,(T,));fg=np.broadcast_to(forget_gates,(T,))
    state=(np.zeros((v.shape[1],k.shape[1])),np.zeros(k.shape[1]));out=[]
    for t in range(T):
        h,state=mlstm_step(q[t],k[t],v[t],ig[t],fg[t],1.,state);out.append(h)
    return np.asarray(out),state[0],state[1]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mlstm_scan(mlstm_scan)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The independent oracle sums writes and intervening forget products directly; it never calls a recurrent helper.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_mlstm_scan passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mlstm_parallel`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

For every `(t,s)` with s≤t, weight the write by input_gate[s] times all forget gates from s+1 through t. Multiply that by the scaled query/key dot product. Normalize each row by `max(abs(row_sum),1)` and apply to values. Return outputs only. Do not divide by the sum of absolute weights: signed cancellation is part of the declared mechanism.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mlstm_parallel(q, k, v, input_gates, forget_gates):
    """Parallel mLSTM core by explicitly enumerating causal gate products."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    T=len(q);ig=np.broadcast_to(input_gates,(T,));fg=np.broadcast_to(forget_gates,(T,));weights=np.zeros((T,T))
    if np.any(ig<0) or np.any(fg<0):raise ValueError("Nonnegative activated gates required")
    for t in range(T):
        for s in range(t+1):weights[t,s]=ig[s]*np.prod(fg[s+1:t+1])
    scores=(q@k.T)/np.sqrt(k.shape[1])*weights
    return (scores@v)/np.maximum(np.abs(scores.sum(1,keepdims=True)),1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mlstm_parallel(mlstm_parallel)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The empty product for a current write is one. The second row of the signed fixture has zero weight sum but nonzero numerator.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_mlstm_parallel passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## An exponential gate can revise scalar memory
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

values = np.array([[1.0], [0.0], [0.0], [-1.0]])
base_i = np.array([[0.0], [-20.0], [-20.0], [0.0]])
revision_i = base_i.copy()
revision_i[-1] = np.log(9.0)
base = slstm_scan(values, base_i, 0.0)[:, 0]
revised = slstm_scan(values, revision_i, 0.0)[:, 0]
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(base, marker="o", label="equal old/new write weights")
ax.plot(revised, marker="s", label="new write weight ×9")
ax.plot(
    slstm_scan(np.zeros_like(values), revision_i, 0.0)[:, 0],
    linestyle="--",
    label="zero-value control",
)
ax.set(
    xlabel="token index",
    ylabel="normalized scalar memory",
    title="A stronger new write revises the remembered sign",
)
ax.legend()
fig.tight_layout()
plt.show()
print("final equal/reweighted", base[-1], revised[-1])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_5_7_02.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

With equal weights the old +1 and the new −1 nearly cancel at the last step, while weighting the new write nine times gives about −0.8. The gap input gates are exp(−20), so the exact value is close to, not exactly, that hand limit.
The gates here are ones we supplied, not learned: this shows that the update can revise a memory, not that a trained xLSTM does.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- sLSTM's memory is a weighted average of its writes, so a stronger new write can overwrite an old one, and a common shift of all the input gates cancels.
- mLSTM's memory is a matrix that stores values under keys. Its recurrent and parallel forms agree, and its normaliser is signed with a floor of 1.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Long filters and the Hyena operator
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A causal convolution can remember an old write without any state to update: $y_t=\sum_{s\leq t}h_{t-s}x_s$. Each output is a weighted sum of the inputs before it, with a weight $h_\ell$ for every lag $\ell$.
For a long filter the sum is slow, and the FFT makes it fast, because convolution in time is multiplication in frequency: transform the signal and the filter, multiply, transform back. We pad with zeros first so that an impulse at the end can't wrap round to the beginning.

Storing one parameter per lag would cost as much as the sequence is long. Hyena instead generates the filter from the position: a small sine-activated network takes the normalised time and its cosine and sine and outputs the filter's value at that lag, then an exponential window shrinks the far lags. The network's parameters don't depend on the length.
A filter can oscillate. "A long filter" is therefore not the same as "the old value stays positive and readable".

The order-two Hyena operator interleaves two long convolutions with two gates computed from the input: $y=x_2\odot(h_2*(x_1\odot(h_1*v)))$. The gates depend on the input, so the whole map isn't a single fixed convolution.

**Make a prediction first:** a single +1 is written at time 0 and passed through the operator with all gates 1. Can a long filter turn that old +1 into a negative number later on?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fft_causal_convolution`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`x` and `kernel` are `(time,channel)` arrays and their time lengths may differ. Pad to at least `len(x)+len(kernel)-1`, transform along time, multiply channel spectra, invert, and keep the first `len(x)` rows. Return real float output. Do not use an unpadded FFT of length len(x): an impulse at the last token would leak backward by circular wraparound.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fft_causal_convolution(x, kernel):
    """Linear causal channelwise convolution using zero-padded FFTs."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if x.ndim!=2 or kernel.ndim!=2 or x.shape[1]!=kernel.shape[1] or len(x)==0 or len(kernel)==0:
        raise ValueError("Nonempty channel-aligned signals required")
    length=len(x)+len(kernel)-1
    size=1<<(length-1).bit_length()
    spectrum=np.fft.rfft(x,n=size,axis=0)*np.fft.rfft(kernel,n=size,axis=0)
    return np.fft.irfft(spectrum,n=size,axis=0)[:len(x)]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fft_causal_convolution(fft_causal_convolution)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Use NumPy convolution only in the independent fixture, not in your FFT implementation. Different kernel and signal lengths catch accidental broadcasting assumptions.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_fft_causal_convolution passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `implicit_filter`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Form rows `[t_normalized, cos(pi*t_normalized), sin(pi*t_normalized)]`, multiply by W1, apply sine, then
multiply by W2. Apply `exp(-absolute_lag*decay)` per output channel. W1 is `(3,hidden)` and W2 `(hidden,channels)`;
no data-dependent filter fitting occurs here. Reject negative decay or nonpositive length. Time normalization
determines the sampled shape, so changing sequence length is not automatically a stationary extrapolation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def implicit_filter(length, W1, W2, decay):
    """Sine-MLP positional filter with a channelwise exponential window."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if type(length) is not int or length<1 or np.any(np.asarray(decay)<0):raise ValueError("Positive length and nonnegative decay required")
    t=np.arange(length,dtype=float)/max(length-1,1)
    positions=np.stack([t,np.cos(np.pi*t),np.sin(np.pi*t)],axis=1)
    return (np.sin(positions@W1)@W2)*np.exp(-np.arange(length)[:,None]*decay)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_implicit_filter(implicit_filter)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Use absolute lag for the decay window and normalized time for the MLP coordinates. They answer different length-scaling questions.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_implicit_filter passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hyena_order_two`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return `gate2 * conv(gate1 * conv(values,filter1),filter2)`. Shapes of values and gates match; filters match channels but can have different lengths. Keep both gates at their respective position. Moving a time-varying gate through convolution changes the operator.
A zero first gate should kill the entire path, whereas a zero at one second-gate position only kills that output position.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hyena_order_two(values, gate1, gate2, filter1, filter2):
    """Two implicit-filter convolutions interleaved with diagonal gates."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return gate2*fft_causal_convolution(gate1*fft_causal_convolution(values,filter1),filter2)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hyena_order_two(hyena_order_two)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Test a nonconstant gate. All-one gates would let an incorrect implementation commute operations without being caught.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_hyena_order_two passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A long filter can reverse an old write
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

W1=np.array([[0.],[1.],[0.]]);W2=np.array([[1.,1.]])
filters=implicit_filter(9,W1,W2,np.array([.1,.3]))
signal=np.zeros((9,2));signal[0]=1
filtered=fft_causal_convolution(signal,filters)
fig,ax=plt.subplots(figsize=(8,3))
for c in range(2):ax.plot(filtered[:,c],marker="o",label=f"implicit channel {c}")
ax.plot(fft_causal_convolution(np.zeros_like(signal),filters)[:,0],linestyle="--",label="zero-input control")
ax.axhline(0,color="black",linewidth=.7);ax.set(xlabel="lag",ylabel="response to the original write",title="Sine-MLP filter shape and decay are both visible");ax.legend();fig.tight_layout();plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_5_7_03.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Yes. With these weights the filter crosses zero near the middle of the window and goes negative: the faster-decaying channel (blue) falls less far than the slower one. A filter that can change sign is a fact about the filter, not a failure of a model: a learned readout could use that sign.
The same write through the order-two operator in Part 4 comes out at −0.396 at lag 7.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- The FFT convolution has to stay causal: it needs zero padding, and the fixture catches the version that wraps round.
- An implicit filter can be long and signed. Its decay window sets how fast it forgets, and its sine-MLP sets whether it oscillates.
- The Hyena operator interleaves two filters with input-dependent gates, so it is more than one fixed convolution.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ One write through five mechanisms
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Griffin's answer to "recurrence forgets, attention can't look far" is to alternate them. A recurrent block gives every token access to an accumulated state, and a local-attention block then lets nearby tokens read each other's states. We'll compose the two as a stack: a recurrent residual, then a local-attention residual.

Then we send the same write through all of the mechanisms. The task is one unit written in channel 0 at time 0, then eight empty positions, with a query at every position that asks for the written value. We read the trace of the RG-LRU, the normalised scalar memory, the addressed matrix memory, a Hyena filter and window-3 attention on exactly this input.
There are two controls on the same axes: a write of the same size in the *wrong channel*, which the readout should not see, and a recurrence that is reset at every step.
Different mechanisms write with different gains, so we divide each trace by its own first response and read the fraction retained, and keep the raw value for the last step. These are traces of equations with the gates we chose: they are not a ranking of trained models, which is what Part 5 is for.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hybrid_stack`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compute `h=x+rg_lru_scan(x,...)`, then `h+local_attention(h@Wq,h@Wk,h@Wv,window)`. All matrices preserve channel width. This exposes how a later attention block reads a residual stream already carrying recurrence information. Reject a conceptual shortcut that averages the outputs of two separate models: that is an ensemble, not this sequential hybrid stack.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hybrid_stack(x, coefficients, input_gates, Wq, Wk, Wv, window):
    """A recurrent residual followed by a local-attention residual."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    h=x+rg_lru_scan(x,coefficients,input_gates)
    return h+local_attention(h@Wq,h@Wk,h@Wv,window)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hybrid_stack(hybrid_stack)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Zeroing an attention value projection should remove only that residual branch, not the recurrence or original stream.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_hybrid_stack passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `retained_fraction`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Use the first element as the declared initial response; reject a zero or nonfinite first response rather than choosing a later maximum after inspecting the curve. Return a new array. This normalization separates memory retention from input gain but does not make different mechanisms equivalent.
In particular a signed later fraction is a sign reversal, not a negative probability.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def retained_fraction(trace):
    """Divide a scalar response trajectory by its first nonzero declared write."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    trace=np.asarray(trace,dtype=float)
    if trace.ndim!=1 or len(trace)==0 or not np.isfinite(trace).all() or trace[0]==0:raise ValueError("Finite nonzero declared initial response required")
    return trace/trace[0]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_retained_fraction(retained_fraction)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Do not shift the reference token or use each method's best later value as its denominator. That would hide input-gain and sign failures.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_retained_fraction passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `trace_error`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Require equal nonempty finite one-dimensional arrays and average squared differences. This metric is descriptive for the declared hand-specified readout, not an empirical trained-model comparison. Keep every query position, including sign reversals and zero responses. Dropping late positions because an attention window expired would change the question.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def trace_error(trace, target):
    """Mean squared query-readout error with all query positions retained."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    trace=np.asarray(trace);target=np.asarray(target)
    if trace.shape!=target.shape or trace.ndim!=1 or len(trace)==0 or not np.isfinite(trace).all() or not np.isfinite(target).all():raise ValueError("Finite aligned query traces required")
    return float(np.mean((trace-target)**2))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_trace_error(trace_error)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A squared error of four at a −1 response is appropriate when the target is +1. Retain that failure.

</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_trace_error passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One write through five mechanisms
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

x = np.zeros((9, 2))
x[0, 0] = 1.0
wrong = x[:, ::-1].copy()
rg = rg_lru_scan(x, 0.8, 1)[:, 0]
scalar = slstm_scan(x, 0.0, 0.0)[:, 0]
keys = np.array([[1.0, 0.0]] + [[0.0, 1.0]] * 8)
queries = np.repeat([[1.0, 0.0]], 9, axis=0)
matrix = mlstm_scan(queries, keys, x, 1.0, 1.0)[0][:, 0]
local = local_attention(np.zeros_like(x), np.zeros_like(x), x, 3)[:, 0]
filter_ = implicit_filter(9, np.array([[0.0], [1.0], [0.0]]), np.ones((1, 2)), 0.1)
hyena = hyena_order_two(x, np.ones_like(x), np.ones_like(x), np.ones((1, 2)), filter_)[:, 0]
traces = {
    "RG-LRU": rg,
    "sLSTM scalar": scalar,
    "mLSTM addressed": matrix,
    "Hyena filter": hyena,
    "window-3 attention": local,
}
wrong_control = rg_lru_scan(wrong, 0.8, 1)[:, 0]
reset_control = rg_lru_scan(x, 0.8, 1, np.arange(9) > 0)[:, 0]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for name, trace in traces.items():
    axes[0].plot(retained_fraction(trace), marker=".", label=name)
axes[0].plot(wrong_control, linestyle="--", label="wrong-channel control")
axes[0].plot(reset_control / rg[0], linestyle=":", label="reset-carry control")
axes[0].set(
    xlabel="lag after fixed write",
    ylabel="fraction of initial readout",
    title="Different mechanisms retain different information",
)
axes[0].legend(fontsize=8)
hybrid = hybrid_stack(x, 0.8, 1, np.eye(2), np.eye(2), np.eye(2), 3)[:, 0]
display(pd.DataFrame({**traces, "wrong-channel control": wrong_control, "hybrid raw": hybrid}))
matrix_plot = np.stack([retained_fraction(trace) for trace in traces.values()] + [wrong_control])
im = axes[1].imshow(matrix_plot, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
axes[1].set(
    yticks=range(6),
    yticklabels=[*traces, "wrong-channel control"],
    xlabel="lag",
    title="Cue response including a matched-norm wrong write",
)
fig.colorbar(im, ax=axes[1], label="fraction of initial response")
fig.tight_layout()
plt.show()
print("raw final RG/local", rg[-1], local[-1])
print(
    "descriptive normalized trace MSE",
    {name: trace_error(retained_fraction(trace), np.ones(9)) for name, trace in traces.items()},
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_5_7_04.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">     RG-LRU  sLSTM scalar  mLSTM addressed  Hyena filter  window-3 attention  \
0  0.600000      1.000000         0.707107  8.414710e-01            1.000000   
1  0.480000      0.500000         0.707107  7.220113e-01            0.500000   
2  0.384000      0.333333         0.707107  5.318777e-01            0.333333   
3  0.307200      0.250000         0.707107  2.766298e-01            0.000000   
4  0.245760      0.200000         0.707107  3.062976e-17            0.000000   
5  0.196608      0.166667         0.707107 -2.264853e-01            0.000000   
6  0.157286      0.142857         0.707107 -3.565283e-01            0.000000   
7  0.125829      0.125000         0.707107 -3.962482e-01            0.000000   
8  0.100663      0.111111         0.707107 -3.780973e-01            0.000000   

   wrong-channel control  hybrid raw  
0                    0.0    3.200000  
1                    0.0    1.625176  
2                    0.0    1.291830  
3                    0.0    0.698687  
4                    0.0    0.558636  
5                    0.0    0.446749  
6                    0.0    0.357317  
7                    0.0    0.285812  
8                    0.0    0.228628  
raw final RG/local 0.10066329600000001 0.0
descriptive normalized trace MSE {'RG-LRU': 0.3411016735464561, 'sLSTM scalar': 0.5424256914700037, 'mLSTM addressed': 0.0, 'Hyena filter': 1.0564293929165267, 'window-3 attention': 0.7438271604938271}</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The window-3 attention loses the write after lag 2 and returns exactly 0 from then on. The RG-LRU keeps a geometric fraction (0.8 per step), and the scalar sLSTM dilutes its write with the empty positions after it, as 1/(lag + 1).
The addressed matrix memory keeps the write at 1.000 of its first response (0.707 raw, from the key scaling), because the empty positions write under a different key, and the signed Hyena filter turns the write negative from lag 5 on.
The wrong-channel control stays at 0 at the queried coordinate, and the reset control is 0 after lag 0, so the traces do depend on the write we meant. The hybrid has a different raw gain, because a recurrent state is added to the residual stream: the table prints it.
These are differences between equations on one task, not a ranking of trained models.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Long support, a stable state, content-addressed reads and the right sign are four different properties. A window forgets exactly, a recurrence fades, a normalised scalar dilutes, and a long filter can reverse.
- The addressed matrix memory is the only one of the five that keeps the write at full strength, and it does so because the empty positions are written under another key.
- Each failure has a visible source in an equation you implemented and an adjacent control that shows the readout depends on the write.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Train them on the same tasks
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The traces above come from gates we chose. In a real model the gates are learned, so the question is what training finds. We train six kinds of model on two tasks and test them on sequences longer than any they saw.

**The tasks.** *Recall* is the multi-query associative recall of [5.6]: a sequence writes $P$ pairs, each a key (one of 256) with a value (one of 16), then asks for the value of every stored key in a random order. Guessing gets 1/16 = 0.0625. *Parity* is the task of [5.5]: random bits, and at every position the right answer is whether the number of 1s so far is odd.
Guessing gets 0.5.
Both are scored only where there is an answer: at the queries for recall and at every bit for parity.

**The models.** Every model has an embedding, two blocks and a head, with width 64 and 85,000 to 95,000 parameters (the model with no mixing has 52,000, because it has nothing to mix with). A block is a residual sequence mixer followed by a residual MLP. The kinds differ only in the mixer:
softmax attention (the reference from 5.6), the Griffin RG-LRU block, sLSTM, mLSTM, Hyena of order 2, and a hybrid whose first layer is an RG-LRU block and whose second is local attention over the last 4 tokens.
The PyTorch mixers repeat your equations for whole batches, with gates read from the input and the scans written so that they train fast. The tests check each one against the NumPy core you built.
Two controls sit on the same axes: a model whose mixer is window-4 attention only, and a model with no mixing at all (each block is only its MLP). They should fail both tasks, and if they don't, the task is not measuring memory.

**The training.** Each model trains for 1,500 steps on sequences of length 16, 32 or 64, drawn at random at every step, with three seeds each. Then we test at lengths 16 to 256, up to four times the longest it trained on.

**Make a prediction first:** past length 64, which family's parity accuracy will fall to chance first? And which of the six will still recall most of the values at length 128?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `length_sweep`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return the accuracy of `model` on `task` (a key of `utils.TASKS`) at each length in `lengths`, as an array of shape `(len(lengths),)`.
For every length, generate a fresh batch with `utils.TASKS[task](n_seqs, length, seed=10_000 + length)` (the same batch for every model), run the model on `(batch.keys, batch.values)` in chunks of `chunk` sequences without gradients, and count the fraction of **labelled** positions where the argmax is the answer.
A position is labelled where `batch.answers != -100`: recall has no answer at the writes, so counting them would score every model as wrong on half the positions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def length_sweep(model, task: str, lengths, n_seqs: int = 128, chunk: int = 32, device="cpu") -> np.ndarray:
    """Accuracy at the labelled positions of `task`, for every sequence length in `lengths`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    accuracy = []
    for length in lengths:
        batch = utils.TASKS[task](n_seqs, length, seed=10_000 + length)
        correct = total = 0
        with t.no_grad():
            for start in range(0, n_seqs, chunk):
                rows = slice(start, start + chunk)
                predictions = model(batch.keys[rows].to(device), batch.values[rows].to(device)).argmax(-1).cpu()
                labelled = batch.answers[rows] != -100
                correct += int((predictions[labelled] == batch.answers[rows][labelled]).sum())
                total += int(labelled.sum())
        accuracy.append(correct / total)
    return np.array(accuracy)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_length_sweep(length_sweep)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`batch.answers != -100` is the mask of labelled positions. Index the predictions and the answers with it before you count. The answers are on the CPU, so move the model's predictions there too, and wrap the forward pass in `torch.no_grad()`.
</details>

<details>
<summary>Expected output</summary>

The test prints `All tests in test_length_sweep passed!`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now train all of them: six kinds and two controls, two tasks, seeds 0, 1 and 2, 48 models in all. The cell prints the parameter counts, and it takes about 5 minutes on the GPU (291 s for us).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SEEDS, LENGTHS, STEPS = (0, 1, 2), (16, 32, 64, 128, 256), 1500
KINDS = utils.KINDS + utils.CONTROLS
start = time.time()
suite = utils.train_suite(KINDS, tuple(utils.TASKS), SEEDS, steps=STEPS, device=device, progress=tqdm)
print(f"trained {sum(len(runs) for runs in suite.values())} models in {time.time() - start:.0f} s on {device}")
print("parameters:", {kind: utils.count_parameters(suite[(kind, 'MQAR')][0]) for kind in KINDS})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">trained 48 models in 291 s on cuda
parameters: {'softmax': 85584, 'rglru': 94672, 'slstm': 93904, 'mlstm': 94424, 'hyena': 90128, 'hybrid': 90128, 'window': 85584, 'mlp': 52304}</pre>
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sweeps = {
    task: {kind: np.stack([length_sweep(model, task, LENGTHS, device=device) for model in suite[(kind, task)]]) for kind in KINDS}
    for task in utils.TASKS
}
for task, per_kind in sweeps.items():
    print(f"{task}: accuracy, mean over {len(SEEDS)} seeds (seed range at the longest length)")
    print(f"{'test length':<36}" + "".join(f"{n:>8}" for n in LENGTHS))
    for kind, runs in per_kind.items():
        print(f"{utils.KIND_NAMES[kind]:<36}" + "".join(f"{x:>8.3f}" for x in runs.mean(0)) + f"   ({runs[:, -1].min():.3f} to {runs[:, -1].max():.3f})")
utils.plot_length_sweeps(sweeps, LENGTHS, train_max=max(utils.TRAIN_LENGTHS))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/length_sweeps.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">MQAR: accuracy, mean over 3 seeds (seed range at the longest length)
test length                               16      32      64     128     256
softmax attention                      1.000   1.000   1.000   1.000   0.998   (0.997 to 0.998)
RG-LRU (Griffin)                       0.561   0.358   0.230   0.171   0.118   (0.115 to 0.120)
sLSTM                                  0.944   0.789   0.505   0.285   0.169   (0.166 to 0.176)
mLSTM                                  1.000   0.999   0.988   0.879   0.505   (0.449 to 0.602)
Hyena order 2                          0.256   0.185   0.145   0.104   0.076   (0.071 to 0.078)
hybrid (RG-LRU + local attention)      0.574   0.360   0.234   0.164   0.116   (0.114 to 0.118)
window-4 attention only                0.182   0.092   0.067   0.065   0.064   (0.062 to 0.065)
no mixing (MLP only)                   0.056   0.062   0.061   0.064   0.062   (0.062 to 0.062)
parity: accuracy, mean over 3 seeds (seed range at the longest length)
test length                               16      32      64     128     256
softmax attention                      0.569   0.532   0.516   0.515   0.507   (0.506 to 0.507)
RG-LRU (Griffin)                       0.998   0.829   0.671   0.585   0.543   (0.538 to 0.550)
sLSTM                                  0.869   0.688   0.598   0.544   0.523   (0.522 to 0.525)
mLSTM                                  0.776   0.633   0.570   0.531   0.517   (0.515 to 0.522)
Hyena order 2                          0.999   0.834   0.674   0.588   0.544   (0.543 to 0.544)
hybrid (RG-LRU + local attention)      0.999   0.830   0.668   0.583   0.542   (0.541 to 0.543)
window-4 attention only                0.560   0.533   0.518   0.512   0.504   (0.503 to 0.505)
no mixing (MLP only)                   0.524   0.515   0.510   0.497   0.499   (0.499 to 0.499)</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

**Recall (left).** Softmax attention is at 1.000 up to 128 tokens and 0.998 at 256: it keeps every key and value, and pays for it with a cache that grows with the sequence.
The mLSTM, whose memory is a matrix of fixed size, is at 1.000 to 0.988 up to 64 tokens (the grey line, the longest it trained on) and then runs out: 0.879 at 128 and 0.505 at 256, with seeds from 0.449 to 0.602.
The sLSTM falls steadily, from 0.944 at 16 tokens to 0.169 at 256: its memory is an average of everything written, so each write's share shrinks as the sequence grows.
The RG-LRU and the hybrid are at 0.56 and 0.57 at 16 tokens and 0.118 and 0.116 at 256, and Hyena never gets above 0.256, even at 16: in 1,500 steps it did not learn this task (we haven't tried longer training or a bigger filter network).
The controls are where they should be. The window-4 model gets 0.182 at 16 tokens, which is what a model that can only see the last four positions can get: in the test of `length_sweep` such a model scores 0.175 there. From 64 tokens on, it and the model with no mixing are at 0.06, guessing.

**Parity (right).** The RG-LRU, Hyena and hybrid models solve parity at 16 tokens (0.998, 0.999 and 0.999) but not at the 32 and 64 they also trained on (0.829, 0.834 and 0.830 at 32; about 0.67 at 64), and by 256 they are at 0.542 to 0.544, close to guessing (0.5). The sLSTM and mLSTM are partial even at 16 (0.869 and 0.776).
Softmax attention and the two controls are at 0.50 to 0.57 throughout.
So the answer to the prediction is that every family loses parity as the length grows, and softmax loses it first, already at 16 tokens. The ones that fit the shortest sequences perfectly are the ones whose state can hold a running value, and they still lose it by 64 tokens.

**The hybrid.** It is level with the plain RG-LRU on recall (0.116 against 0.118 at 256) and on parity (0.542 against 0.543). Its attention only looks at the last 4 tokens, and the key it needs is dozens of positions back, so the attention layer adds nothing here. A hybrid is only as good as what its attention can reach.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- On recall, softmax attention is at 1.000 to 128 tokens and 0.998 at 256. The mLSTM's matrix memory holds up to the longest training length (0.988 at 64) and then runs out (0.879 at 128, 0.505 at 256). The sLSTM falls from 0.944 to 0.169. The RG-LRU and the hybrid end at about 0.12, and Hyena did not learn the task in this budget (0.256 at 16 tokens).
- On parity, nothing holds. The RG-LRU, Hyena and the hybrid are at 0.998 to 0.999 at 16 tokens and 0.54 at 256, and softmax is at 0.51 to 0.57 throughout.
- The hybrid is level with the plain RG-LRU on both tasks, because its attention can only see the last 4 tokens. The window-only and MLP-only controls sit at guessing on the same axes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

**Make a prediction first:** only the recurrence coefficient changes, from a = 0.8 to a = 0.95. The write is smaller (the gain is $\sqrt{1-a^2}$) but it decays more slowly. Which raw RG-LRU value is larger at lag 8?
Run the cell, then change `play_a` and watch the table.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_a = 0.95
play = rg_lru_scan(x, play_a, 1)[:, 0]
display(pd.DataFrame({"a=.8 raw": rg, f"a={play_a} raw": play, f"a={play_a} fraction": retained_fraction(play), "wrong-channel control": rg_lru_scan(wrong, play_a, 1)[:, 0]}))
print("raw value at lag 8, a = 0.8 and a = 0.95:", round(float(rg[-1]), 4), round(float(play[-1]), 4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">   a=.8 raw  a=0.95 raw  a=0.95 fraction  wrong-channel control
0  0.600000    0.312250         1.000000                    0.0
1  0.480000    0.296637         0.950000                    0.0
2  0.384000    0.281806         0.902500                    0.0
3  0.307200    0.267715         0.857375                    0.0
4  0.245760    0.254329         0.814506                    0.0
5  0.196608    0.241613         0.773781                    0.0
6  0.157286    0.229532         0.735092                    0.0
7  0.125829    0.218056         0.698337                    0.0
8  0.100663    0.207153         0.663420                    0.0
raw value at lag 8, a = 0.8 and a = 0.95: 0.1007 0.2072</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

The larger coefficient retains a larger fraction (0.95⁸ = 0.663 against 0.168) but starts from a smaller write (0.312 against 0.6), and at lag 8 it wins: 0.207 against 0.101. The wrong-channel control stays at 0 in both.
Is there a lag at which a = 0.8 is ahead? Look at lag 0.
</details>

Now change one more thing. Add a write of −1 in the same channel at the last position (`x[-1, 0] = -1.0` on a copy), and ask what the recurrence returns after the revision, and what a window-3 attention would.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

revised = x.copy()
revised[-1, 0] = -1.0
rg_revised = rg_lru_scan(revised, 0.8, 1)[:, 0]
window_revised = local_attention(np.zeros_like(revised), np.zeros_like(revised), revised, 3)[:, 0]
print("RG-LRU state at the last position, old write only / with a -1 revision:", round(float(rg[-1]), 4), round(float(rg_revised[-1]), 4))
print("window-3 attention at the last position:", round(float(window_revised[-1]), 4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">RG-LRU state at the last position, old write only / with a -1 revision: 0.1007 -0.4993
window-3 attention at the last position: -0.3333</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

The recurrence's last state is the old write's remainder plus the new one: 0.101 − 0.6 = −0.499. It reports the sum of what it was given, weighted by age. The window attention has dropped the old write and sees only the new −1 among zeros, so it returns −1/3 = −0.333.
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
You've built four kinds of memory and trained six kinds of model on recall and parity. We ran five more experiments, changing one thing each time, and we haven't shown you any of them. Before you see them, predict them.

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

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking gives one point for every pair of runs you put in the right order. Write `=` when you think two runs land within 0.05 of each other.
The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The measures.** Questions 1, 2 and 5 are about the traces of Part 4, which are exact. Questions 3 and 4 are about **accuracy at the labelled positions**, as in Part 5, averaged over seeds 0, 1 and 2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A slower recurrence &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The RG-LRU with a = 0.8 had a raw value of 0.101 at lag 8, from a write of 0.6.

**This question changes.** You change the coefficient and nothing else.

```diff
- rg_lru_scan(x, 0.8, 1)
+ rg_lru_scan(x, 0.95, 1)
```

The raw value at lag 8 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.15 | 0.15 to 0.25 | 0.25 to 0.4 | 0.4 or more |

## Q2. Sixteen empty steps &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The normalised scalar memory (sLSTM, all gates 1) kept 1/9 = 0.111 of its first response after 8 empty steps.

**This question changes.** You leave 16 empty steps instead of 8.

```diff
- x = np.zeros((9, 2)); x[0, 0] = 1.0
+ x = np.zeros((17, 2)); x[0, 0] = 1.0
```

The fraction of the first response left at the last step, `retained_fraction(slstm_scan(x, 0., 0.)[:, 0])[-1]`, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.02 | 0.02 to 0.04 | 0.04 to 0.08 | 0.08 to 0.2 | 0.2 or more |

## Q3. Twice as long as anything it trained on &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 15 points (one per pair)

**From the lesson.** Part 5's recall sweep ran the six models up to 256 tokens. They trained on up to 64.

**This question changes.** You compare the six at length 128, where a sequence writes 64 pairs.

```diff
- length_sweep(model, "MQAR", (16, 32, 64))
+ length_sweep(model, "MQAR", (128,))   # A: softmax  B: RG-LRU  C: sLSTM  D: mLSTM  E: Hyena  F: hybrid
```

**Rank A to F** by recall, lowest first, for example `E < B = F < C < D < A`. Use `=` for runs within 0.05 of each other.

## Q4. A wider window &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The hybrid (an RG-LRU block, then attention over the last 4 tokens) was close to the plain RG-LRU on parity at the longest lengths.

**This question changes.** You let the hybrid's attention look at the last 8 tokens, and train three new hybrids on parity (seeds 0, 1, 2).

```diff
- utils.TinyLM("hybrid", seed=seed)
+ utils.TinyLM("hybrid", window=8, seed=seed)
```

Its parity accuracy at length 256, averaged over the seeds, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.505 | 0.505 to 0.525 | 0.525 to 0.575 | 0.575 to 0.7 | 0.7 or more |

## Q5. A fast filter decay &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The order-two Hyena operator with a decay of 0.1 on the filter turned the write negative, down to -0.396 at lag 7.

**This question changes.** You decay the filter much faster.

```diff
- filter_ = implicit_filter(9, W1, W2, 0.1)
+ filter_ = implicit_filter(9, W1, W2, 0.5)
```

The most negative value of the Hyena trace is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.3 | -0.3 to -0.1 | -0.1 to -0.01 | -0.01 to 0 | 0 or more (never negative) |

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
    "Q3": "",  # e.g. "E < B = F < C < D < A"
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
        "Q1": Interval("c", points=2),
        "Q2": Interval("c", points=2),
        "Q3": Ranking("E < F = B < C < D < A"),
        "Q4": Interval("c", points=3),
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
<summary>Reveal - Q1: a slower recurrence</summary>

| run | raw value at lag 8 |
| --- | --- |
| a = 0.8 (Part 1) | 0.101 |
| a = 0.95 | 0.207 |

**Answer: c.** The raw value at lag 8 doubles, to 0.207.

**The mental model.** Part 1's trace is a gain times a decay: the write is $\sqrt{1-a^2}$ (0.312 for a = 0.95, against 0.6) and it keeps $a^8$ of itself (0.663, against 0.168). The slower decay wins by a factor of 0.207/0.101 = 2.06, as the Try-it cell showed.

If you chose e, you forgot that a larger a also writes less: 0.663 alone would put it above 0.4. If you chose a or b, you expected the smaller write to win.
</details>

<details>
<summary>Reveal - Q2: sixteen empty steps</summary>

| run | fraction of the first response left |
| --- | --- |
| 8 empty steps (Part 4) | 0.111 (1/9) |
| 16 empty steps | 0.0588 (1/17) |

**Answer: c.** The scalar memory is a running average of the writes, so the first write's share after $n$ empty steps is $1/(n+1)$.

**The mental model.** Part 4's sLSTM trace, 1/(lag + 1): with all gates 1 every position, empty or not, is a write of equal weight, and the empty ones write zero.

If you chose d, you treated the memory as decaying more slowly than it does; if you chose b, you expected it to decay as fast as the RG-LRU.
</details>

<details>
<summary>Reveal - Q3: twice as long as anything it trained on</summary>

| model | recall at length 128, mean over seeds 0, 1, 2 |
| --- | --- |
| A: softmax attention | 1.000 |
| B: RG-LRU | 0.171 |
| C: sLSTM | 0.285 |
| D: mLSTM | 0.879 |
| E: Hyena order 2 | 0.104 |
| F: hybrid | 0.164 |

**Answer: `E < F = B < C < D < A`.** B and F are 0.007 apart, inside the tolerance of 0.05. E is 0.060 below F, outside it.

**The mental model.** Part 5's figure. Softmax keeps every key, so it doesn't run out. The mLSTM's matrix addresses its writes by key, so it holds on until the pairs outnumber its dimensions (0.988 at 64 tokens, 0.879 at 128). The sLSTM averages its writes, so each pair's share keeps shrinking (0.285).
The RG-LRU and the hybrid are the same on recall, because the hybrid's attention only sees 4 tokens. Hyena didn't learn the task.

If you put F above B, you expected the attention layer to add recall. If you put E above C, you expected a long filter to recall without having been trained to.
</details>

<details>
<summary>Reveal - Q4: a wider window</summary>

| run | parity accuracy at length 256 |
| --- | --- |
| window 8, seeds 0, 1, 2 | 0.542, 0.533, 0.538 (mean 0.538) |
| window 4 (Part 5) | 0.541 to 0.543 (mean 0.542) |

**Answer: c.** Doubling the window leaves the hybrid where it was.

**The mental model.** Part 5: parity needs the whole history, and a window of 8 sees 8 bits of it. The recurrent layer carries the rest and already lost it by 256 tokens, so a bigger window has little to add.

If you chose d or e, you expected attention to give the hybrid state-tracking it lacked. If you chose a or b, you expected the wider window to get in the way.
</details>

<details>
<summary>Reveal - Q5: a fast filter decay</summary>

| run | most negative value of the Hyena trace |
| --- | --- |
| decay 0.1 (Part 4) | -0.396 (lag 7) |
| decay 0.5 | -0.032 (lag 6) |

**Answer: c.** The trace still turns negative, from lag 5, but the negative lobe is twelve times smaller.

**The mental model.** Part 3's filter is a sine-MLP multiplied by $e^{-\text{lag}\cdot\text{decay}}$. The sine crosses zero at the same lag whatever the decay, so the sign change stays; a decay of 0.5 multiplies the later lags by $e^{-2.5}$ to $e^{-4}$ and shrinks what is left, in both of the operator's convolutions.

If you chose d or e, you took the faster decay to remove the sign change. If you chose a or b, you expected the size of the lobe not to depend on the window.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **A recurrence's trace is a gain times a decay** (Q1): with a = 0.95 the write is smaller (0.312) but fades more slowly (0.663 after 8 steps), and the raw value at lag 8 doubles, from 0.101 to 0.207.
- **A normalised scalar memory is a running average** (Q2): the first write's share is 1/(lag + 1), so 16 empty steps leave 0.059.
- **Fixed-size memories run out at different lengths, and a short window adds nothing** (Q3, Q4): at 128 tokens recall is 1.000 for softmax, 0.879 for the mLSTM and 0.10 to 0.29 for the rest, and a hybrid with a window of 8 is where one with a window of 4 was on parity (0.538 against 0.542).
- **A filter's window multiplies its sine** (Q5): decaying the Hyena filter five times faster keeps the sign change but shrinks the negative lobe from -0.396 to -0.032.

## Try it yourself - reproduce one result

Three seeds is not many. Train the RG-LRU and the mLSTM again on recall with seeds 3, 4 and 5, and compare their recall at length 128 with Part 5's.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

extra = {}
for kind in ("rglru", "mlstm"):
    extra[kind] = []
    for seed in (3, 4, 5):
        model = utils.TinyLM(kind, seed=seed)
        utils.train_model(model, "MQAR", steps=STEPS, seed=seed, device=device)
        extra[kind].append(length_sweep(model.eval(), "MQAR", (128,), device=device)[0])
    print(f"{kind:<6} recall at length 128, seeds 3 to 5: {np.round(extra[kind], 3).tolist()}  mean {np.mean(extra[kind]):.3f}   (seeds 0 to 2: {sweeps['MQAR'][kind][:, LENGTHS.index(128)].mean():.3f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">rglru  recall at length 128, seeds 3 to 5: [0.179, 0.148, 0.173]  mean 0.167   (seeds 0 to 2: 0.171)
mlstm  recall at length 128, seeds 3 to 5: [0.905, 0.887, 0.846]  mean 0.879   (seeds 0 to 2: 0.879)</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

On seeds 3 to 5 the mLSTM recalls 0.905, 0.887 and 0.846 at 128 tokens (mean 0.879), against 0.879 on seeds 0 to 2, and the RG-LRU 0.179, 0.148 and 0.173 (mean 0.167) against 0.171. Six seeds give the same picture as three: here the ordering of the families doesn't depend on the seeds, though the mLSTM's value moves by a few points from seed to seed (0.846 to 0.905).
</details>

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reuses the models of Part 5 and trains the three window-8 hybrids of Q4 (about 20 seconds). You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the answers written in the key above are still the ones these runs produce.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e a value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


q1 = float(rg_lru_scan(x, 0.95, 1)[-1, 0])
long_x = np.zeros((17, 2))
long_x[0, 0] = 1.0
q2 = float(retained_fraction(slstm_scan(long_x, 0.0, 0.0)[:, 0])[-1])
q3 = {name: float(sweeps["MQAR"][kind][:, LENGTHS.index(128)].mean()) for name, kind in zip("ABCDEF", ("softmax", "rglru", "slstm", "mlstm", "hyena", "hybrid"))}
q4_runs = []
for seed in SEEDS:
    model = utils.TinyLM("hybrid", window=8, seed=seed)
    utils.train_model(model, "parity", steps=STEPS, seed=seed, device=device)
    q4_runs.append(length_sweep(model.eval(), "parity", (256,), device=device)[0])
q4 = float(np.mean(q4_runs))
q5_filter = implicit_filter(9, np.array([[0.0], [1.0], [0.0]]), np.ones((1, 2)), 0.5)
q5_trace = hyena_order_two(x, np.ones_like(x), np.ones_like(x), np.ones((1, 2)), q5_filter)[:, 0]
q5 = float(q5_trace.min())

print(f"Q1: RG-LRU, a = 0.95, raw value at lag 8: {q1:.3f}")
print(f"Q2: sLSTM, 16 empty steps, fraction left: {q2:.4f}")
print("Q3: recall at length 128, mean over 3 seeds: " + ", ".join(f"{k} {v:.3f}" for k, v in q3.items()))
print(f"Q4: hybrid, window 8, parity at length 256, seeds 0 to 2: {np.round(q4_runs, 3).tolist()}  mean {q4:.3f}")
print(f"Q5: Hyena, filter decay 0.5, most negative trace value: {q5:.4f} (decay 0.1: {hyena[:].min():.3f})")
utils.plot_quiz_runs(
    {"Q1\nRG-LRU\na=0.95": q1, "Q2\nsLSTM\n17 steps": q2, **{f"Q3 {k}": v for k, v in q3.items()}, "Q4\nhybrid w=8\nparity 256": q4, "Q5\nHyena\ndecay 0.5": q5},
    "The quiz runs (Q1, Q2 and Q5 are trace values; Q3 and Q4 are accuracies)", "value", {"guessing on recall": 1 / utils.N_VALUES, "guessing on parity": 0.5},
)

# the written key must still be what these runs produce
assert letter(q1, [0.05, 0.15, 0.25, 0.4]) == quiz.questions["Q1"].key, "Q1 key has drifted"
assert letter(q2, [0.02, 0.04, 0.08, 0.2]) == quiz.questions["Q2"].key, "Q2 key has drifted"
ranking = Ranking.from_values(q3, eps=0.05)
assert ranking.grade(quiz.questions["Q3"].key_text)[0] == ranking.out_of, "Q3 key has drifted"
assert letter(q4, [0.505, 0.525, 0.575, 0.7]) == quiz.questions["Q4"].key, "Q4 key has drifted"
assert letter(q5, [-0.3, -0.1, -0.01, 0.0]) == quiz.questions["Q5"].key, "Q5 key has drifted"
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: RG-LRU, a = 0.95, raw value at lag 8: 0.207
Q2: sLSTM, 16 empty steps, fraction left: 0.0588
Q3: recall at length 128, mean over 3 seeds: A 1.000, B 0.171, C 0.285, D 0.879, E 0.104, F 0.164
Q4: hybrid, window 8, parity at length 256, seeds 0 to 2: [0.542, 0.533, 0.538]  mean 0.538
Q5: Hyena, filter decay 0.5, most negative trace value: -0.0323 (decay 0.1: -0.396)
The written key matches these runs.</pre>
</details>

<details>
<summary>Help - how should I read this figure?</summary>

Q1, Q2 and Q5 are values of the traces of Part 4: 0.207, 0.059 and -0.032 (the last is the most negative value, so its bar points down). The six bars for Q3 are recall at 128 tokens: softmax (A) at 1.000, the mLSTM (D) at 0.879, and the other four between 0.104 and 0.285, against the dotted line of guessing on recall (0.0625).
Q4 is the window-8 hybrid's parity accuracy at 256 tokens, 0.538, just above the dotted line of guessing on parity (0.5).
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

- **Every number is tiny.** The models have two layers, width 64 and about 90,000 parameters, and train for 1,500 steps. The lengths at which each family gives out depend on that size and on how long we trained: the mLSTM's matrix is key-width by value-width, and a wider key would hold more. Hyena's recall of 0.256 at 16 tokens says it didn't learn the task in this budget.
Published work finds long-convolution models behind attention on recall, but that is for larger models trained much longer; we haven't tried.
- **The PyTorch mixers are your cores with learned gates, not the full architectures.** The sLSTM's gates read the input, not the previous hidden state, so it has no recurrent memory mixing. The mLSTM uses sigmoid gates, not the stabilised exponential ones of the paper.
The Hyena has no short convolution, and its filters sample time in units of the 64 tokens it trained on, so past 64 the sine-MLP is asked about positions it never saw. The Griffin block lacks the paper's exact normalisation and gate layout.
- **Parity is one state-tracking task, and nothing here solves it.** The RG-LRU's coefficient is between 0 and 1, which cannot flip a sign (the point of [5.5]). A model with negative transitions might hold parity to 256: we haven't built one here.
- **Neither task is language.** Recall and parity have exact answers, which is why we chose them, but they say little about how these models do on text.
- **Three seeds are few.** The quiz and the Try-it show the ordering holds on six, but the mLSTM's value at 256 tokens ranged from 0.449 to 0.602 across three.
- **The RecurrentGemma reading is of weights, not behaviour.** We read one parameter per channel at a neutral gate, without running the model.

## RecurrentGemma-2B: what did Google's RG-LRU learn?

Your trained Griffin blocks start from decays that last tens of tokens. What does a released Griffin use? `google/recurrentgemma-2b` is a 2.7-billion-parameter language model built from RG-LRU blocks and local attention.
The decay of every channel comes from one parameter, $\Lambda$, and a gate that is 0.5 when it is neutral, so we can read how far back each channel remembers without running the model: it is `rg_coefficients(0, Λ)`, the function you wrote in Part 1.
The checkpoint is gated and about 11 GB, but each $\Lambda$ is a 10 kB array, so the loader below reads just those bytes (it needs your Hugging Face token to have access to the repository).

**Make a prediction first:** at a neutral gate, after how many tokens has a typical RecurrentGemma-2B channel forgotten a write down to 1%: about 3, 30 or 300? Will the layers differ much?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

recurrentgemma_lambda = utils.load_recurrentgemma_decay_parameters()


def neutral_horizon(decay_parameter, remaining=0.01):
    """Tokens until a write has fallen to `remaining` of itself, at a neutral gate (sigmoid = 0.5)."""
    a = rg_coefficients(np.zeros_like(decay_parameter), decay_parameter)
    return np.log(remaining) / np.log(a)


rg_horizons = {layer: neutral_horizon(lam.astype(float)) for layer, lam in sorted(recurrentgemma_lambda.items())}
ours = {
    f"{task} (trained here), layer {layer}": neutral_horizon(suite[("rglru", task)][0].blocks[layer].mixer.Lambda.detach().cpu().numpy().astype(float))
    for task in utils.TASKS for layer in (0, 1)
}
print(f"RecurrentGemma-2B: {len(rg_horizons)} recurrent layers, {len(next(iter(rg_horizons.values())))} channels each")
print("median horizon (tokens) by layer:", {layer: round(float(np.median(h)), 1) for layer, h in rg_horizons.items()})
print("share of channels with a horizon over 100 tokens:", {layer: round(float((h > 100).mean()), 3) for layer, h in rg_horizons.items()})
print("ours, median / longest:", {name: (round(float(np.median(h)), 1), round(float(h.max()), 1)) for name, h in ours.items()})
utils.plot_decay_spectra(rg_horizons, ours)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/recurrentgemma_horizons.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">RecurrentGemma-2B: 18 recurrent layers, 2560 channels each
median horizon (tokens) by layer: {0: 5.6, 1: 4.6, 3: 6.9, 4: 5.8, 6: 7.6, 7: 6.8, 9: 5.8, 10: 6.3, 12: 6.7, 13: 6.5, 15: 7.1, 16: 6.6, 18: 7.8, 19: 7.8, 21: 9.6, 22: 9.0, 24: 7.0, 25: 6.1}
share of channels with a horizon over 100 tokens: {0: 0.076, 1: 0.045, 3: 0.045, 4: 0.046, 6: 0.036, 7: 0.037, 9: 0.027, 10: 0.026, 12: 0.024, 13: 0.027, 15: 0.02, 16: 0.024, 18: 0.02, 19: 0.024, 21: 0.02, 22: 0.016, 24: 0.008, 25: 0.014}
ours, median / longest: {'MQAR (trained here), layer 0': (86.4, 3403.8), 'MQAR (trained here), layer 1': (76.4, 3313.8), 'parity (trained here), layer 0': (81.3, 3835.4), 'parity (trained here), layer 1': (69.9, 3738.4)}</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

The answer to the prediction is about 3 to 10: at a neutral gate the median channel of every recurrent layer forgets a write to 1% within 4.6 tokens (layer 1) to 9.6 tokens (layer 21), and the layers differ little.
A minority of channels are long-lived: between 0.8% (layer 24) and 7.6% (layer 0) of the channels have a horizon over 100 tokens, and the box plot's whiskers reach about 250.
Your trained blocks look very different: their median horizon is 70 to 86 tokens, a factor of ten longer. That is mostly where they started, because we initialised every channel with a neutral coefficient between 0.9 and 0.999, as the Griffin paper does; we haven't checked how far training moved them.
Two cautions. The gate is not always neutral: it scales the log of the coefficient up and down token by token, so a channel's real decay changes with the input, and these horizons are the middle of that range. And a short median doesn't mean the model can't look back: it has its long-lived channels and its local attention.
We haven't run the model, so nothing here says what it does with text.
</details>

## Anomaly hunt

Why can a larger recurrence coefficient produce a smaller initial write? When does its slower decay compensate? Derive the scalar response $\sqrt{1-a^2}\,a^t$ and compare two values of $a$ at a lag you choose *before* you look.

Parity is a state-tracking task, and in Part 5 the RG-LRU and Hyena models fit it at the lengths they trained on and then lose it. Why can neither of them carry it to length 256? Think about what a coefficient between 0 and 1 can do to a state that has to flip sign, and look back at the negative-eigenvalue Mamba of [5.5].
Then pick one model from Part 5 and find the first position at which its parity accuracy falls below 0.8.

**Open questions.** Does a hybrid with *global* attention in its second layer recall at lengths the window-4 hybrid cannot? Does the mLSTM's recall at 256 tokens improve with a wider key (its memory is key-width by value-width)? The released xLSTM and StripedHyena models are 7B-parameter checkpoints: what would you read in their weights, as you did for RecurrentGemma's?

## Further reading

- [Griffin](https://arxiv.org/abs/2402.19427): RG-LRU, recurrent blocks and local-attention hybrids.
- [RecurrentGemma](https://github.com/google-deepmind/recurrentgemma): the official model and its cache contract.
- [xLSTM](https://arxiv.org/abs/2405.04517): exponential gates, normalised scalar memories and matrix memories.
- [Official xLSTM implementation](https://github.com/NX-AI/xlstm): the stabilised kernels and full blocks that this lesson leaves out.
- [Hyena Hierarchy](https://arxiv.org/abs/2302.10866): implicit long filters interleaved with input-dependent gating.
- [Official Hyena code](https://github.com/HazyResearch/safari): the filter, projection and convolution implementation.
- [Zoology](https://arxiv.org/abs/2312.04927): multi-query associative recall, and why gated convolutions fall behind attention on it.
- [Language Model "Shape"](https://alexzhang13.github.io/blog/2026/shape/): an essay by Alex Zhang on how a language model's input and output structure shapes what it can be used for, a useful companion to the question of what an architecture's memory is for.
'''
