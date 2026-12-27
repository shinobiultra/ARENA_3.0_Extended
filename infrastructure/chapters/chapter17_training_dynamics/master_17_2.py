# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "Build a copying circuit",
        "icon": "1-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Measure more than an attention stripe",
        "icon": "2-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Intervene on the mechanism",
        "icon": "3-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "From fixed circuits to training checkpoints",
        "icon": "4-circle-fill",
        "subtitle": "(25%)"
    },
    {
        "title": "Held-out Quiz",
        "icon": "bullseye",
        "subtitle": "(15%)"
    },
    {
        "title": "Bonus",
        "icon": "star",
        "subtitle": ""
    }
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [17.2] Induction Heads in Hand-Built Circuits
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-12.png" width="350">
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
By the end of this notebook, you will have shown that a two-stage attention circuit can copy a repeated token continuation, using token-level loss and a previous-token ablation alongside a wrong-value control.

`A B C D A B C` — what comes next? A head that attends from the final `C` to the **first `D`** can copy the answer. Merely attending to the earlier `C` copies the wrong token. How could a dot-product attention head find the token *after* a match?

In a two-layer attention-only transformer, an earlier previous-token head can write the previous token into each position. A later head can match its current token against that stored key: at the first `D`, the stored previous token is `C`. You will implement this circuit and make it fail in two different ways.

The checkpoint coordinate in this notebook is an **explicitly chosen circuit strength**, not optimizer time.
These are deterministic constructed checkpoints, not a measured emergence trajectory. This distinction lets us
test mechanism and measurement without inventing training evidence. A native study also calls for a trained
two-layer model, phase-change analysis, training-time freezing, and public Pythia checkpoints; those native
experiments remain pending.

Budget: roughly 90–120 minutes; the reference computation takes seconds on CPU.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.2] Intro to Mech Interp.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Build a copying circuit

> ##### Learning Objectives
>
> - Construct previous-token keys and causal prefix-matching attention; check the exact token positions.

### 2️⃣ Measure more than an attention stripe

> ##### Learning Objectives
>
> - Implement prefix matching, next-token loss, in-context improvement and a weight-composition diagnostic.

### 3️⃣ Intervene on the mechanism

> ##### Learning Objectives
>
> - Compare a controlled family of fixed circuits with previous-token ablation and a wrong-value control.

### 4️⃣ From fixed circuits to training checkpoints

> ##### Learning Objectives
>
> - Design an honest phase-change analysis and edit the repeated-token organism.

### 🎯 Held-out Quiz

Predict how a second matching key, a conflicting continuation and a stronger output change the loss. Distinguish evidence for the circuit from a gain you can get without it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Use the repository environment. This study edition needs only NumPy and Matplotlib, runs on CPU, and downloads nothing.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from itertools import product
chapter = "chapter17_training_dynamics"
section = "part2_induction_head_emergence"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part2_induction_head_emergence.tests as tests
import part2_induction_head_emergence.utils as utils
MAIN = __name__ == "__main__"
np.set_printoptions(precision=4, suppress=True)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Build a copying circuit
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At position $i$, an attention row indexes source positions $j$. A causal model allows $j\leq i$. First we make a clean periodic sequence with no accidental token duplicates inside one period. This isolates prefix matching from token-frequency effects. In a natural-language experiment, repeated tokens and beginning-of-sequence handling require additional controls.

We represent tokens as rows of the identity matrix, $E\in\mathbb R^{T\times V}$. The previous-token head has $P_{ij}=1$ when $j=i-1$, and zero otherwise. Row zero is deliberately all zero: no invented previous token. Its output $K=PE$ stores the previous token at each source position.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `repeat_tokens`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return a one-dimensional integer sequence with `repeats` copies of `0,...,period-1`. Require period >=2 and repeats >=2. This controlled fixture removes accidental within-block repeats.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def repeat_tokens(period, repeats=3):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if period < 2 or repeats < 2:
        raise ValueError("Need a nontrivial repeated block")
    return np.tile(np.arange(period), repeats)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_repeat_tokens(repeat_tokens)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Use `tile`, not `repeat`; these place copies along different axes.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">repeat_tokens(3, 2) = [0, 1, 2, 0, 1, 2]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `previous_attention`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Build a [T,T] previous-token attention matrix. Row zero has no source and sums to zero; every other row sums to one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def previous_attention(length):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return np.eye(length, k=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_previous_attention(previous_attention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Think of which diagonal corresponds to source = destination - 1.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Rows 1–3 copy positions 0–2; row 0 is zero.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `prefix_keys`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Given token IDs [T], return [T,V] previous-token keys. `strength=0` ablates this head; `strength=1` gives exact token keys. Do not shift with wraparound.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def prefix_keys(tokens, vocab, strength=1.0):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    one_hot = np.eye(vocab)[tokens]
    return strength * previous_attention(len(tokens)) @ one_hot
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_prefix_keys(prefix_keys)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Apply the previous-token attention to one-hot value vectors.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">prefix_keys([2,0,1],3) has rows zero, e₂, e₀.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `causal_softmax`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Normalize square attention scores [T,T] along the source axis, with all strictly future entries exactly zero. Use stable exponentials.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def causal_softmax(scores):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mask = np.tril(np.ones_like(scores, dtype=bool))
    x = np.where(mask, scores, -np.inf)
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_causal_softmax(causal_softmax)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Mask before finding the maximum, and normalize rows.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Zero scores give causal-uniform rows [1], [1/2,1/2], [1/3,1/3,1/3].</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

small_tokens=repeat_tokens(3,2)
small_keys=prefix_keys(small_tokens,3)
print("position token previous-key-token ablated-key-norm")
for i,(token,key) in enumerate(zip(small_tokens,small_keys)):
    previous=int(key.argmax()) if key.sum() else "none"
    print(i,int(token),previous,0.)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - why is row zero different?</summary>

For tokens 0,1,2,0,1,2 the stored previous-token IDs are none,0,1,2,0,1. The ablated-key norm is zero everywhere. A circular shift would store the final token at row zero and leak information from beyond the prefix.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

You can now construct keys without leaking a future token. A good-looking stripe can still copy the wrong value, so our next measurements include the actual token prediction.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Measure more than an attention stripe
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Queries are current one-hot tokens. Scores are $S=\beta EK^\top$, with inverse temperature $\beta$. The first
matching key occurs at the position **after** the previous occurrence of the current token. We evaluate
offsets 0 through p-2 within the first and second blocks, deliberately excluding each block-boundary
transition so the early/repeated comparison uses matched within-block offsets. With three repeats, the final
token of the second block does have an observed next-token target in the third block; it is excluded by this
scoring convention, not because its target is missing. Only the final token of the entire sequence lacks an
observed next-token target.

Prefix matching is the mean attention mass at the analytically known source $j=i-p+1$ for period $p$. This is
an attention diagnostic, not a causal effect. The copying readout forms vocabulary logits $L=\alpha AE$.
Cross-entropy uses the next token, never the current token. Our in-context improvement compares mean
early-block loss to repeated-block loss on corresponding offsets. Units are nats/token; positive means lower
repeated-context loss.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `induction_pattern`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return [T,T] causal attention from current-token queries and previous-token keys. `beta` scales similarity; it is not a learned parameter in this fixture.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def induction_pattern(tokens, vocab, strength=1.0, beta=12.0):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    q = np.eye(vocab)[tokens]
    k = prefix_keys(tokens, vocab, strength)
    return causal_softmax(beta * q @ k.T)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_induction_pattern(induction_pattern)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The keys are attached to source positions. The query at second A matches the previous-token key stored at first B.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">For [0,1,2,0,1,2], attention[3,1] and attention[4,2] exceed .99.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `prefix_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Average attention at the known induction source over second-block destinations `period ... 2*period-2`. Exclude the final offset of the second block to match the within-block offsets used for the early/repeated loss comparison. In the three-repeat fixture that excluded destination still has an observed target; only the final destination of the entire sequence has no target.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def prefix_score(attention, period):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    dest = np.arange(period, 2*period-1)
    return float(attention[dest, dest-period+1].mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_prefix_score(prefix_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Use paired advanced indexing, not a Cartesian submatrix.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">A fixture with stripe entries .2 and .8 has prefix score .5.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `copy_logits`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return vocabulary logits [T,V] by attending to **current source tokens** as values. A wrong-value control will deliberately rotate these value IDs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def copy_logits(attention, tokens, vocab, scale=8.0):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return scale * attention @ np.eye(vocab)[tokens]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_copy_logits(copy_logits)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Multiply attention by the value one-hots; previous-token keys and current-token values are different objects.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">For source tokens [1,0], attention [.25,.75], scale 4: logits [3,1].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `next_token_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compute [T-1] next-token negative log probability with stable log-sum-exp. Exclude the final logits row, which has no observed next token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def next_token_loss(logits, tokens):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x = logits[:-1]
    m = x.max(axis=-1)
    log_z = m + np.log(np.exp(x-m[:,None]).sum(axis=-1))
    return log_z - x[np.arange(len(tokens)-1), tokens[1:]]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_next_token_loss(next_token_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Each row i is scored against tokens[i+1], with one log-normalizer per row.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Known probabilities .75 and .8 give losses .287682 and .223144 nats.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `icl_gain`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compare corresponding offsets in first and second block, excluding each block’s final destination. Return early mean minus repeated mean in nats/token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def icl_gain(losses, period):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return float(losses[:period-1].mean() - losses[period:2*period-1].mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_icl_gain(icl_gain)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The boundary at period-1 predicts the next block and should not enter this paired-offset comparison.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Loss [3,5,999,1,2,999] with period 3 gives gain 2.5 nats.</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

worked_tokens=repeat_tokens(4,3)
worked_attention=induction_pattern(worked_tokens,4)
worked_logits=copy_logits(worked_attention,worked_tokens,4)
wrong_logits=copy_logits(worked_attention,(worked_tokens+1)%4,4)
print("destination current expected clean-top1 wrong-value-top1")
for i in range(4,7):
    print(i,int(worked_tokens[i]),int(worked_tokens[i+1]),int(worked_logits[i].argmax()),int(wrong_logits[i].argmax()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">destination current expected clean-top1 wrong-value-top1
4 0 1 1 2
5 1 2 2 3
6 2 3 3 0</pre>

</details>

The attention pattern is identical in both columns. Correct source selection needs the correct value and readout maps to implement copying.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

A prefix score asks where the head looks. Next-token loss asks whether its values and readout make that attention useful. Neither metric alone identifies learned emergence.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Intervene on the mechanism
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A composition diagnostic should inspect the *path*, not only each matrix norm. For compatible maps $A,B$, use $\|AB\|_F/(\|A\|_F\|B\|_F)$. A high value indicates aligned maps but is neither an induction score nor a proof of behavior. We use a one-hot path where the diagnostic can be checked analytically, then ablate its earlier write.

Our intervention sets the previous-token write to zero before constructing later keys. This is an inference-time intervention. Freezing a head during optimization would additionally change the learned trajectory and possible compensatory routes; that separate experiment is not performed here.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_previous`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return new keys with all previous-token content zeroed. Preserve the input array. This function is the explicit intervention boundary for future cached-model adapters.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ablate_previous(keys):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return np.zeros_like(keys)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ablate_previous(ablate_previous)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Construct a new array; mutation could corrupt the clean condition.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">The ablated keys are zero and the clean cache is unchanged.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `composition_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compute the normalized Frobenius norm of the composed path. Define zero-norm paths to have score zero.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def composition_score(a, b):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.linalg.norm(a @ b) / denom) if denom else 0.0
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_composition_score(composition_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Use the norm of the matrix product, not the product of separate scores.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Identity 2x2 path: 0.707107; disjoint rank-one paths: 0.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `first_crossing`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return the first coordinate whose measured score reaches the frozen threshold; return None if absent. Preserve the supplied ordering. Never choose the threshold after inspecting the curve.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def first_crossing(coordinates, scores, threshold):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    hits = np.flatnonzero(np.asarray(scores) >= threshold)
    return coordinates[int(hits[0])] if len(hits) else None
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_first_crossing(first_crossing)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

A crossing in a deterministic parameter sweep is a measurement threshold, not optimizer emergence.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">[.1,.9,.8] first reaches .85 at coordinate 20.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At strength 1, will zeroing previous-token keys reduce prefix score below .3? Will rotating only the value IDs preserve prefix matching while damaging repeated-block loss?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

period = 4
tokens = repeat_tokens(period, 3)
strengths = np.array([0., .05, .1, .2, .4, .7, 1.])
scores, gains, clean_loss, wrong_loss, ablated_loss = [], [], [], [], []
for strength in strengths:
    attn = induction_pattern(tokens, period, strength)
    loss = next_token_loss(copy_logits(attn, tokens, period), tokens)
    wrong = next_token_loss(copy_logits(attn, (tokens+1)%period, period), tokens)
    keys = ablate_previous(prefix_keys(tokens, period, strength))
    ablated = causal_softmax(12 * np.eye(period)[tokens] @ keys.T)
    abl_loss = next_token_loss(copy_logits(ablated, tokens, period), tokens)
    scores.append(prefix_score(attn, period)); gains.append(icl_gain(loss, period))
    clean_loss.append(loss[period:2*period-1].mean())
    wrong_loss.append(wrong[period:2*period-1].mean())
    ablated_loss.append(abl_loss[period:2*period-1].mean())
print("strength prefix repeated_loss wrong_value_loss ablated_loss")
for row in zip(strengths, scores, clean_loss, wrong_loss, ablated_loss):
    print(" ".join(f"{v:.4f}" for v in row))
fig, axes = plt.subplots(1,3,figsize=(14,4))
axes[0].imshow(induction_pattern(tokens,period),vmin=0,vmax=1,cmap="magma")
axes[0].set(title="Clean fixed copying circuit",xlabel="Source position",ylabel="Destination position")
axes[1].plot(strengths,scores,"o-",label="Prefix match")
axes[1].axhline(prefix_score(induction_pattern(tokens,period,0),period),ls="--",color="gray",label="Previous-token ablation")
axes[1].set(title="Mechanism coordinate, not training",xlabel="Chosen previous-token strength",ylabel="Mean stripe attention")
axes[1].legend()
for vals,label in [(clean_loss,"Clean"),(wrong_loss,"Wrong values"),(ablated_loss,"Previous-token ablation")]:
    axes[2].plot(strengths,vals,"o-",label=label)
axes[2].set(title="Same tokens and scoring offsets",xlabel="Chosen previous-token strength",ylabel="Repeated-block NLL (nats/token)")
axes[2].legend(); utils.finish_figure(fig)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/induction_mechanism_signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The stripe belongs one position **after** a previous token match. At high strength, the clean values copy the
continuation; rotating value IDs leaves attention unchanged but predicts the wrong token. The zero-key control
has causal-uniform attention. This separates attending correctly from copying correctly. At strength zero,
rotated values happen to improve loss (.8668 versus 2.2255) because numeric token IDs are cyclically ordered:
this control is not a universally useless readout. At strength one it has loss 8.0007 versus .0010 for clean
copying, so it exposes the specific high-strength mechanism. This low-strength anomaly is a reason to inspect
controls across the whole curve.

The horizontal coordinate was chosen by us, so a sharp change here is a property of a nonlinear readout, not evidence of a training phase transition.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("composition scores at strength 0 and 1:",
      composition_score(np.zeros((4,4)),np.eye(4)),
      composition_score(np.eye(4),np.eye(4)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">composition scores at strength 0 and 1: 0.0 0.5</pre>

</details>

For every nonzero scalar multiple of the same identity path the normalized score stays .5. Thus this weight diagnostic deliberately does **not** track the strength-dependent behavioral change. In a native transformer use the actual embedding, previous-head OV and later-head QK maps with declared axes; do not infer emergence merely from a normalized map score.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

You have a mechanistic sufficiency example and a controlled inference-time lesion. You do not yet have evidence that SGD discovers this circuit or that a loss bump marks its birth.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ From fixed circuits to training checkpoints
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Reference measurement</summary>

<pre style="white-space: pre-wrap">period 4, strength 1:
prefix score ≈ 1.0000
repeated-block NLL clean ≈ .0010
repeated-block NLL zero keys ≈ 2.2255
repeated-block NLL rotated values ≈ 8.0007</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Change the period to 6 while keeping the attention temperature fixed. Predict the prefix score and repeated loss first: there are now more nonmatching keys competing for mass. Then try a block containing repeated token IDs; explain why the single-source stripe metric becomes incomplete. Do not tune the threshold until the control looks persuasive.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_period = 6
play_tokens = repeat_tokens(play_period, 3)
play_attn = induction_pattern(play_tokens, play_period)
play_uniform = induction_pattern(play_tokens, play_period,0)
fig, ax = plt.subplots(figsize=(7,3))
for attn,label in [(play_attn,"Prefix-copy fixture"),(play_uniform,"Ablated keys")]:
    losses = next_token_loss(copy_logits(attn,play_tokens,play_period),play_tokens)
    ax.plot(np.arange(len(losses)),losses,"o-",label=label)
ax.set(xlabel="Destination token position",ylabel="NLL (nats)",title="Play: more competing keys")
ax.legend();utils.finish_figure(fig)
print("prefix score",round(prefix_score(play_attn,play_period),4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/induction_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Native checkpoint bridge

A native adapter must cache **attention probabilities**, the previous-token head’s output, and logits on the
same ordered tokens at every checkpoint. Feed these arrays into your visible `prefix_score`, `next_token_loss`,
and `icl_gain`; record a matrix path diagnostic separately. Pythia checkpoints provide a source-grounded way
to ask whether the same diagnostics co-occur across real optimization time, but a token/revision-matched
analysis has not run here.

For the two-layer attention-only training experiment, freeze data, optimizer, seed, checkpoint cadence,
smoothing, onset threshold and loss-bump definition before execution. Compare normal training to the
predeclared previous-token-head freeze and a matched unrelated-head freeze. Report train loss,
repeated-context measurements on monitored DEV, and untouched TEST only if it really stayed unopened. A finite
repeated-token fixture is a circuit diagnostic, not language-model generalization.

**Anomaly hunt:** a head has high prefix score but no in-context improvement. Which of keys, values, output projection, scoring offsets or alternate routes would you inspect first? Your wrong-value control is a concrete counterexample to the claim that attention alone establishes function.

## Summary of 4️⃣

You can now state exactly which arrays and counterfactuals the native experiment must supply, without filling the missing evidence with a planted trajectory.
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
You find a head with an enormous in-context gain. Someone else finds a head with a faint stripe. Which do you investigate first? These five experiments use the same copying circuit as before. By the end you should be able to give a counterexample to either shortcut.

Positions start at zero. Unless a question changes them, use three copies of `[0, 1, 2, 3]`, four vocabulary items, strength 1, `beta=12` and output scale 8.

This follows the prediction exercises in [Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).
Spend about **25 minutes**. Read the five changes and commit to one answer and a sentence of reasoning for each.
Name a result from the lesson that informed your prediction. Leave the new runs until after you have scored your answers.

Easy asks you to reuse a familiar calculation. Medium changes one of its assumptions. Hard asks you to predict
a quantity in a new setting. The four interval questions are worth three points each, with full credit only
for the correct interval. The ranking earns one point per correctly ordered pair. There are **18 points**.
Your score stays in this notebook.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A stripe by chance · Easy · 3 points

**From the lesson.** Deleting the previous-token signal makes every visible source equally attractive. The prefix score reads one designated cell from each row.

**This question changes** the period in that ablated run. The score still skips the last token in the second block.

```diff
- period = 4
+ period = 9
  tokens = repeat_tokens(period, 3)
  attn = induction_pattern(tokens, period, strength=0)
  score = prefix_score(attn, period)
```

What is the mean prefix score?

**a** below 0.04 · **b** 0.04 to 0.09 · **c** 0.09 to 0.13 · **d** 0.13 to 0.18 · **e** at least 0.18
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Who gets credit for a copy? · Medium · 3 points

**From the lesson.** The first successor of token 0 is stored at position 1. In the third copy, position 5 also has 0 as its preceding token.

**This question changes** the reader and the strength. Each matching key now has seven times the unnormalized weight of an ordinary key.

```diff
- attn = induction_pattern(tokens, 4)
- mass = attn[4, 1]
+ attn = induction_pattern(tokens, 4, strength=np.log(7) / 12)
+ mass = attn[8, 1] + attn[8, 5]
```

How much attention do the **two successors together** receive?

**a** below 0.25 · **b** 0.25 to 0.40 · **c** 0.40 to 0.60 · **d** 0.60 to 0.80 · **e** at least 0.80
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Four ways to read the same row · Medium · 6 points

**From the lesson.** Rotating the values preserved the stripe and changed the loss. A different control erases the stripe without zeroing the value writes.

**This question changes** the four runs being compared. Each run scores only the next token after position 8, the first 0 of the third copy.

```diff
- logits = copy_logits(attn, tokens, 4)
+ # For each (strength, rotation, scale) below
+ attn = induction_pattern(tokens, 4, strength)
+ logits = copy_logits(attn, (tokens + rotation) % 4, 4, scale)
+ loss = next_token_loss(logits, tokens)[8]
```

Rank the four losses **from smallest to largest**. Use `<` between names and `=` for differences of at most 0.01 nat.

| Name | Strength | Rotation | Scale |
|---|---:|---:|---:|
| FLAT | 0 | 0 | 8 |
| ROTATE | 1 | 1 | 8 |
| CLEAN | 1 | 0 | 8 |
| OFF | 1 | 0 | 0 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Two memories disagree · Hard · 3 points

**From the lesson.** When successive copies agree, two matching keys can add evidence for the same answer.

**This question changes** only the middle block. Swap its 1 and 2, recompute both keys and values, and keep the last block intact.

```diff
  tokens = repeat_tokens(4, 3)
+ tokens[5:7] = [2, 1]
  attn = induction_pattern(tokens, 4)
  loss = next_token_loss(copy_logits(attn, tokens, 4), tokens)
```

Predict `loss[8]` in nats. The correct next token is still 1.

**a** below 0.85 · **b** 0.85 to 1.20 · **c** 1.20 to 1.60 · **d** 1.60 to 3.50 · **e** at least 3.50
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. An impressive gain with no keys · Hard · 3 points

**From the lesson.** In-context gain subtracts mean repeated-block loss from first-block loss. Both means exclude the block boundary.

**This question changes** only the output scale on an already ablated head. Keep the correct values and uniform causal attention.

```diff
  attn = induction_pattern(tokens, 4, strength=0)
- logits = copy_logits(attn, tokens, 4)
+ logits = copy_logits(attn, tokens, 4, scale=16)
  gain = icl_gain(next_token_loss(logits, tokens), 4)
```

How large is the gain in nats per token?

**a** below 0 · **b** 0 to 0.5 · **c** 0.5 to 2 · **d** 2 to 5 · **e** at least 5
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1": "",  # a to e
    "Q2": "",  # a to e
    "Q3": "",  # ranking from low to high
    "Q4": "",  # a to e
    "Q5": "",  # a to e
}
my_reasons = {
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
The next cell contains the key and scores your answers. Fill in the cell above before scrolling down.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking
quiz = Quiz({
    "Q1": Interval("b", points=3),
    "Q2": Interval("d", points=3),
    "Q3": Ranking("CLEAN < OFF < FLAT < ROTATE"),
    "Q4": Interval("a", points=3),
    "Q5": Interval("e", points=3),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1. A stripe by chance</summary>

**Answer b.** The score is **0.076323**.

**The mental model.** At position 9 the mask allows ten sources, including the destination. The last scored row allows seventeen. Average the eight entries $1/10,\ldots,1/17$.

If you chose c, you may have divided by the period. If you chose a because there are 27 tokens, check which columns survive the mask.

</details>

<details>
<summary>Reveal - Q2. Who gets credit for a copy?</summary>

**Answer d.** The two sources receive **0.666667** in total, one third each.

**The mental model.** Of nine visible keys, two have weight 7 and seven have weight 1. The copied token collects both writes. A metric watching only address 1 would see $7/21$.

If you chose b, you got the score of one address right. The copy logits group sources by the token they write.

</details>

<details>
<summary>Reveal - Q3. Four ways to read the same row</summary>

**Answer** `CLEAN < OFF < FLAT < ROTATE`. The losses are **0.0010, 1.3863, 1.6924 and 8.0008** nats.

**The mental model.** The clean head copies 1. Turning the output off gives every token probability 1/4. Flat attention instead counts the visible values. There are three zeros and only two ones, so it favors a wrong answer. The rotated head confidently writes 2.

If you tied OFF and FLAT, draw the histogram at row 8. Uniform attention and uniform predictions can differ.

</details>

<details>
<summary>Reveal - Q4. Two memories disagree</summary>

**Answer a.** The loss is **0.711299** nats. Almost all the attention stays on the same two addresses, but they now write different tokens.

**The mental model.** Both matched values get logits near 4 while the other two logits are near zero. The probability of the target is about $e^4/(2e^4+2)$, just under a half. The small excess over $\log 2$ is the mass left for the other tokens.

If you chose c, you may have expected the circuit to give up and predict uniformly. Inspect the two large logits first.

</details>

<details>
<summary>Reveal - Q5. An impressive gain with no keys</summary>

**Answer e.** The gain reaches **6.989005** nats. The two mean losses are **10.375679** and **3.386674**. At scale 8 they were 5.500160 and 2.225496.

**The mental model.** In the first block a histogram over visible values gives no write to the upcoming unseen token. Increasing the scale makes that error more confident. In the next block the token has appeared, so the loss grows more slowly. Both losses got worse while their difference improved.

If you chose b because the keys are absent, compare each mean with the no-output loss of $\log 4$. You can make a large apparent improvement by damaging the baseline.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- Sum the weights of all addresses writing a target before interpreting a stripe.
- Change a value while keeping the matching keys fixed to distinguish copying from routing.
- Inspect both terms of an improvement score, especially after an ablation.

### Try it yourself - reproduce one result

Can you get Q2 from a nine-entry vector of unnormalized weights without calling the attention implementation? Then give one of the two sources a different value. Which number stays the same?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# Optional check for Q2. Keep the weights fixed. If only index 1 still writes the target, use weights[1] for its numerator.
weights = np.array([1, 7, 1, 1, 1, 7, 1, 1, 1], dtype=float)
print("Combined attention", weights[[1, 5]].sum() / weights.sum())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The key runs

These deterministic runs reconstruct the inputs, so edits to your earlier examples will not change the key.
Each interval and all six pairwise comparisons are checked against the answers above.

<details>
<summary>Help - how should I read this figure?</summary>

On the left, Q1 averages single addresses and Q2 adds the weights of two addresses. The middle panel holds the scoring position fixed. Shorter bars mean a better prediction. On the right each downward slope is an apparent learning gain. Compare the endpoints vertically to see whether either loss actually improved.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

long_tokens = repeat_tokens(9, 3)
chance = prefix_score(induction_pattern(long_tokens, 9, strength=0), 9)
standard = repeat_tokens(4, 3)
weak = induction_pattern(standard, 4, strength=np.log(7) / 12)
mass = weak[8, [1, 5]].sum()
def quiz_losses(sequence, strength=1.0, rotation=0, scale=8.0):
    pattern = induction_pattern(sequence, 4, strength)
    logits = copy_logits(pattern, (sequence + rotation) % 4, 4, scale)
    return next_token_loss(logits, sequence)
ranking_runs = {
    "FLAT": quiz_losses(standard, strength=0)[8],
    "ROTATE": quiz_losses(standard, rotation=1)[8],
    "CLEAN": quiz_losses(standard)[8],
    "OFF": quiz_losses(standard, scale=0)[8],
}
conflict = standard.copy()
conflict[5:7] = [2, 1]
disagreement = quiz_losses(conflict)[8]
ablated = [quiz_losses(standard, strength=0, scale=k) for k in (8, 16)]
interval_runs = {
    "Q1": (chance, [0.04, 0.09, 0.13, 0.18]),
    "Q2": (mass, [0.25, 0.40, 0.60, 0.80]),
    "Q4": (disagreement, [0.85, 1.20, 1.60, 3.50]),
    "Q5": (icl_gain(ablated[1], 4), [0, 0.5, 2, 5]),
}
for name, (value, _) in interval_runs.items():
    print(f"{name}  {value:.6f}")
print("Q3", {name: round(float(value), 6) for name, value in ranking_runs.items()})
for k, nll in zip((8, 16), ablated, strict=True):
    print(f"Scale {k}  first {nll[:3].mean():.6f}  repeated {nll[4:7].mean():.6f}")
fig, panels = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
panels[0].bar(["Q1 stripe", "Q2 both"], [chance, mass], color=["0.6", "C0"])
panels[0].set(title="Where does the weight go?", ylabel="Attention mass", ylim=(0, 1))
row_losses = {**ranking_runs, "Q4 clash": disagreement}
panels[1].barh(list(row_losses), list(row_losses.values()), color=["C0", "C3", "C2", "0.6", "C1"])
panels[1].set(title="Which token gets the write?", xlabel="Loss at position 8 (nats)")
for nll, label in zip(ablated, ("Scale 8", "Scale 16"), strict=True):
    panels[2].plot(["First", "Repeated"], [nll[:3].mean(), nll[4:7].mean()], "o-", label=label)
panels[2].set(title="Q5 · No matching keys", ylabel="Mean loss (nats)")
panels[2].legend()
utils.finish_figure(fig)
for number, (value, edges) in interval_runs.items():
    letter = "abcde"[sum(value >= edge for edge in edges)]
    assert quiz.questions[number].key == letter, (number, value, letter)
fresh_order = Ranking.from_values(ranking_runs, eps=0.01)
assert quiz.questions["Q3"].grade(fresh_order.key_text)[0] == 6, fresh_order.key_text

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
# ☆ Bonus
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Limitations

The organism is a constructed two-stage attention circuit with one-hot keys and values. No optimizer, trained two-layer model, Pythia checkpoint download, full weight-composition analysis or training-time freezing is executed. We establish implementation and causal sufficiency on the public finite sequence, not learned emergence or independent language-model evaluation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further Reading

- [Olsson et al.: In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) — empirical phase changes and induction-circuit evidence.
- [Biderman et al.: Pythia](https://arxiv.org/abs/2304.01373) — controlled public training checkpoints, not measurements loaded by this notebook.
- [ARENA induction circuits](https://arena-chapter1-transformer-interp.streamlit.app/) — model-hook implementation background.
'''
