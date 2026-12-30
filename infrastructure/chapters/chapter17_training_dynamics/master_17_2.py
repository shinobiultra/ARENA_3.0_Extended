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
        "subtitle": "(10%)"
    },
    {
        "title": "Same score, different heads",
        "icon": "4-circle-fill",
        "subtitle": "(35%)"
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

In Parts 1 to 3 the horizontal axis is a **circuit strength that we choose**, not training time. That lets you test the mechanism and your measurements where you know the truth.

Part 4 turns to real training: ten runs of Pythia-14M, a small language model, saved again and again along the way.
Two checkpoints of one run get the same score on your copying task. Do they use the same head for it, a different one,
or a little of many?

Plan for about 100 to 140 minutes. Everything runs on a CPU. Parts 1 to 3 take seconds. Part 4 downloads four small checkpoints (213 MB together) and computes for about a minute.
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
> - Implement prefix matching, next-token loss and in-context improvement.

### 3️⃣ Intervene on the mechanism

> ##### Learning Objectives
>
> - Compare a controlled family of fixed circuits with previous-token ablation and a wrong-value control.

### 4️⃣ Same score, different heads

You move from your own circuit to a trained model and remove its heads one at a time, at several moments of training.

> ##### Learning Objectives
>
> - Implement the removal of one head and compare all heads of a trained model at two checkpoints.
> - Write a rule for when the leading head has changed, and apply it to ten training runs.
> - Judge a transplant experiment by its control.

### 🎯 Held-out Quiz

Predict what is left when two heads are removed together, and how a conflicting continuation and a stronger output change the loss. Distinguish evidence for the circuit from a gain you can get without it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Use the repository environment. A CPU is enough. Parts 1 to 3 need only NumPy and Matplotlib. Part 4 uses PyTorch and TransformerLens, and downloads 213 MB of model checkpoints.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import sys
from functools import partial
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch as t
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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

You have a circuit that is sufficient for copying, and an ablation that switches it off. You chose every weight yourself, so this says nothing yet about what training finds. That is the next part.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Same score, different heads
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In your circuit you know which head does the copying, because you put it there. In a trained model nobody did. Is there one copying head? And does it keep that job while training goes on?

[Pythia-14M](https://arxiv.org/abs/2304.01373) is a small language model with 6 layers of 4 attention heads. It was
trained [ten times from ten random starting points](https://arxiv.org/abs/2503.09543), and each run was saved again
and again along the way. We follow the run with seed 1.

The task is the one from Part 1, with real words. A prompt has 24 different random words, and then the first 12 of
them once more. The word that should come next is the thirteenth. The model has to pick it from 50,304 tokens. If it
just named some word of the prompt, it would be right about once in 24 tries, which is 11 of 256 prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def last_logits(model, tokens, hooks=()):
    """Logits at the last position only, which is where we read the answer. Shape (batch, vocab)."""
    with t.inference_mode(), model.hooks(fwd_hooks=list(hooks)):
        resid = model(tokens, stop_at_layer=model.cfg.n_layers)
        return model.unembed(model.ln_final(resid[:, -1:]))[:, -1]


def count_correct(model, tokens, answers, hooks=()):
    return int((last_logits(model, tokens, hooks).argmax(-1) == answers).sum())

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer = utils.load_tokenizer()
prompt_ids, answer_position = utils.word_prompts(tokenizer)
prompts = t.tensor(prompt_ids)
answers = prompts[:, answer_position]
pythia = {step: utils.load_pythia(seed=1, step=step) for step in (64_000, 143_000)}

print("Prompt:", tokenizer.decode(prompts[0, 1:].tolist()))
print("Right answer:", tokenizer.decode([int(answers[0])]))
for step, model in pythia.items():
    print(f"step {step:>7,}: {count_correct(model, prompts, answers)} of {len(prompts)} right")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Prompt:  controvers poll should transcription short monitor cop transfer throw shot structural girl morph print smaller extends after ring disput relationships responsibility recording ident deploy controvers poll should transcription short monitor cop transfer throw shot structural girl
Right answer:  morph
step  64,000: 209 of 256 right
step 143,000: 209 of 256 right</pre>

</details>

The two checkpoints are 79,000 training steps apart and get exactly the same score. Going by the score, nothing happened in between.

To look inside, we remove one head at a time and count again. "Remove" needs a choice. Setting a head's output to zero
would also take away what the head adds to every prompt alike, and the later layers rely on that. So we replace the
output by its **mean over all prompts**. Whatever the head says about *this* prompt is gone, the rest stays. You met
this as mean ablation in [1.2] Intro to Mech Interp.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `remove_head`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

This is a hook function for `hook_z`. It gets `z`, the outputs of all heads in one layer, with shape `(batch, position, head, d_head)`.

At the **last position**, replace the output of `head` by its mean over the batch. Leave every other position and head alone, and return `z`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def remove_head(z, hook, head):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    z = z.clone()
    z[:, -1, head] = z[:, -1, head].mean(0)
    return z
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_remove_head(remove_head)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

After you pick one position and one head, which axes are left? Over which of them do the prompts differ?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `correct_without_each_head`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Remove each head of the model on its own and count how many prompts are still right. Return the counts as an array of shape `(n_layers, n_heads)`.

`count_correct` takes a list of hooks. A hook is a pair of a name, here `"blocks.{layer}.attn.hook_z"`, and a function that takes `z` and `hook`. For this model that makes 24 forward passes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def correct_without_each_head(model, tokens, answers):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    counts = np.zeros((model.cfg.n_layers, model.cfg.n_heads), dtype=int)
    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            hook = (f"blocks.{layer}.attn.hook_z", partial(remove_head, head=head))
            counts[layer, head] = count_correct(model, tokens, answers, [hook])
    return counts
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_correct_without_each_head(correct_without_each_head)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`functools.partial` can fix the argument `head` before the model calls your hook. How many hooks should be active in each forward pass?

</details>

**Make a prediction first:** at step 64,000 the model gets 209 prompts right. How many of its 24 heads cost it more than half of those when you remove them: none, one or several?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

without = {64_000: correct_without_each_head(pythia[64_000], prompts, answers)}
print("Right answers at step 64,000 without each head")
print("         " + "".join(f"  H{head} " for head in range(4)))
for layer, row in enumerate(without[64_000]):
    print(f"layer {layer}  " + "".join(f"{count:>4} " for count in row))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Right answers at step 64,000 without each head
           H0   H1   H2   H3 
layer 0   210  207  208  197 
layer 1   202  208  200  186 
layer 2   176  207  208  212 
layer 3   204  211  211  212 
layer 4   210  151   13  203 
layer 5   210  208  209  209 </pre>

</details>

One head stands out. Without L4H2 (layer 4, head 2) 13 right answers are left, about as many as for naming any word of the prompt. Its neighbour L4H1 comes second, and most of the other heads hardly matter for this task.

**Make a prediction first:** step 143,000 has the same score. Which head will hurt most there: L4H2 again, L4H1, or a head that didn't matter before?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

without[143_000] = correct_without_each_head(pythia[143_000], prompts, answers)
print("                 step 64,000   step 143,000")
print(f"all heads        {count_correct(pythia[64_000], prompts, answers):>11}   {count_correct(pythia[143_000], prompts, answers):>12}")
for head in (2, 1):
    print(f"without L4H{head}     {without[64_000][4, head]:>11}   {without[143_000][4, head]:>12}")
rest = [i for i in range(24) if i not in (17, 18)]
print(f"without another  {np.median(without[64_000].ravel()[rest]):>11.0f}   {np.median(without[143_000].ravel()[rest]):>12.0f}   (median of 22 heads)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">                 step 64,000   step 143,000
all heads                209            209
without L4H2              13            159
without L4H1             151            102
without another          208            204   (median of 22 heads)</pre>

</details>

The same 209 right answers now depend on a different head. Is one of these two checkpoints an accident? We ran your function on 17 checkpoints of this run and saved the counts. Your own numbers are the stars.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

saved = utils.load_head_costs()  # the axis of length 2 holds two prompt sets; yours is the second
k_steps = saved["seed1_steps"] / 1000
counts = saved["seed1_correct_without"][:, 1]
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, height_ratios=[1, 2])
top.plot(k_steps, saved["seed1_correct"][:, 1], "o-", color="black", ms=4)
top.set(title="The score: right answers with all heads", ylabel="Right (of 256)", ylim=(0, 256))
for head, color in ((1, "C0"), (2, "C1")):
    bottom.plot(k_steps, counts[:, 16 + head], "o-", color=color, ms=4, lw=2.5, label=f"without L4H{head}")
bottom.plot(k_steps, np.median(counts[:, rest], axis=1), color="0.6", ls="--", label="without another head (median of 22)")
for step in (64_000, 143_000):
    top.plot(step / 1000, count_correct(pythia[step], prompts, answers), "*", color="black", ms=16)
    for head, color in ((1, "C0"), (2, "C1")):
        bottom.plot(step / 1000, without[step][4, head], "*", color=color, ms=18, mec="black")
bottom.set(title="The same model with one head removed (stars: your own counts)", xlabel="Training step (thousands)", ylabel="Right (of 256)", ylim=(0, 256))
bottom.legend(loc="upper left", ncols=3, fontsize=9)
utils.finish_figure(fig)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/same_score_different_heads.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** suppose you had only looked at step 64,000 and written "L4H2 is the copying head of this model". What would be wrong with that sentence?

<details><summary>Answer</summary>

It's true of one checkpoint. L4H2 matters most from step 8,000 to step 96,000. Before and after that it's L4H1. The score doesn't tell you: from step 32,000 on it moves between 183 and 218 without a trend, and the lines cross underneath.

The attention patterns don't tell you either. Both heads look at the right word almost all the time, at step 64,000
(0.95 and 0.92 more attention than on a wrong word) and at step 143,000 (0.97 and 0.96). You saw in Part 2 that a head
can look at the right place and still write the wrong thing. Here two heads look at the right place, and what changes
is how much each one contributes.

So a sentence about a head needs a checkpoint, and a training run.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How often does this happen?

One run is a story. There are ten, and we need a rule that says when the leading head has changed.

The obvious rule is to compare the strongest head early in training with the strongest head at the end. It has a trap.
With 24 heads, two of them can be about equally strong, and then chance decides which one comes first. So we use two
separate sets of 256 prompts. Set A **picks** the two leaders, set B has to **confirm** them.

For each head we measure how far the right word's lead over a wrong word shrinks when the head is removed, as a fraction of the full lead. We call this fraction the head's *cost*. It's finer than counting right answers.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `leader_change`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

You get four arrays with one cost per head: early and late in training, on set A and on set B. Return `(verdict, first, last)`.

- `first` and `last` are the most costly heads on set A, early and late.
- The verdict is `"same"` if they are the same head.
- It is `"changed"` if set B confirms both: `first` costs at least `lead` more than `last` early, and `last` costs at least `lead` more than `first` late.
- Otherwise it is `"unclear"`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def leader_change(early_a, late_a, early_b, late_b, lead=0.1):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    first, last = int(np.argmax(early_a)), int(np.argmax(late_a))
    if first == last:
        return "same", first, last
    confirmed = early_b[first] - early_b[last] >= lead and late_b[last] - late_b[first] >= lead
    return ("changed" if confirmed else "unclear"), first, last
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_leader_change(leader_change)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Which set may you use to choose a head, and which one only to compare the two heads you've already chosen?

</details>

**Make a prediction first:** in how many of the ten runs does the leading head change between the first checkpoint that can do the task and the last one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def head_name(i):
    return f"L{i // 4}H{i % 4}"


run_steps = list(saved["steps"])
cost = saved["cost"] / saved["margin"][..., None]  # run, checkpoint, prompt set, head
verdicts = []
print("run       first   last   verdict")
for run in range(10):
    early = run_steps.index(saved["learned"][run])  # the first checkpoint that can do the task
    verdict, first, last = leader_change(cost[run, early, 0], cost[run, -1, 0], cost[run, early, 1], cost[run, -1, 1])
    verdicts.append(verdict)
    print(f"{'original' if run == 0 else f'seed {run}':<8}  {head_name(first)}    {head_name(last)}   {verdict}")
print({verdict: verdicts.count(verdict) for verdict in ("changed", "same", "unclear")})

fig, ax = plt.subplots(figsize=(10, 4.6))
colors = ["#9ecae1", "#fdae6b", "#a1d99b", "#d4b9da"]
for run in range(10):
    order = []
    for column, i in enumerate(range(1, len(run_steps))):
        ranked = np.argsort(-cost[run, i, 1])
        clear = cost[run, i, 1, ranked[0]] - cost[run, i, 1, ranked[1]] >= 0.1
        if ranked[0] not in order:
            order.append(ranked[0])
        ax.barh(run, 1, left=column - 0.5, color=colors[order.index(ranked[0])], alpha=1 if clear else 0.35, edgecolor="white")
        ax.text(column, run, head_name(ranked[0]), ha="center", va="center", fontsize=9, color="black" if clear else "0.45")
ax.set_xticks(range(len(run_steps) - 1), [f"{step:,}" for step in run_steps[1:]])
ax.set_yticks(range(10), ["original"] + [f"seed {run}" for run in range(1, 10)])
ax.invert_yaxis()
ax.set_xlim(-0.5, len(run_steps) - 1.5)
ax.set(xlabel="Training step", ylabel="Training run")
ax.set_title("Which head costs most?\nBlue: the first leader. Orange, green: later ones. Pale: ahead by less than 0.1", fontsize=11)
utils.finish_figure(fig)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/who_leads.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">run       first   last   verdict
original  L3H3    L3H1   changed
seed 1    L4H1    L4H1   same
seed 2    L4H1    L3H2   changed
seed 3    L4H3    L4H3   same
seed 4    L5H3    L4H2   changed
seed 5    L3H2    L3H2   same
seed 6    L4H2    L4H2   same
seed 7    L3H1    L3H1   same
seed 8    L5H1    L4H1   changed
seed 9    L3H3    L3H0   changed
{'changed': 5, 'same': 5, 'unclear': 0}</pre>

</details>

**Question:** your rule says "same" for seed 1, the run you have just watched change. Is the rule wrong?

<details><summary>Answer</summary>

It answers a narrower question. It only compares the two ends, and in seed 1 the lead goes from L4H1 to L4H2 and back again. The picture shows the same for seed 6. So "same" means "the same head at both ends", not "nothing happened".

By the rule the leader changes in **5 of 10** runs. We fixed the rule before we measured the nine extra runs. The
number does depend on the task: when the models copy letters instead of words, the same rule finds **3 of 10**. We
noticed the detour of seed 1 only afterwards, when we looked through the results. It's a good example, but it can't
tell you how common such detours are.

Notice also that the leading heads differ from run to run. A head's number means nothing outside its run.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A leader can lose its place in two ways: it gets worse, or another head overtakes it. A fraction can't tell these apart, so here is the cost in logits, without dividing by anything.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("Cost of removing a head, in logits")
print("                  step " + "".join(f"{step:>9,}" for step in run_steps[1:]))
for run, heads in ((0, (15, 13)), (1, (18, 17))):
    for head in heads:
        row = saved["cost"][run, 1:, 1, head]
        print(f"{'original' if run == 0 else f'seed {run}':<9} {head_name(head)}        " + "".join(f"{value:>9.2f}" for value in row))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Cost of removing a head, in logits
                  step     2,000    3,000    5,000    8,000   16,000   32,000   64,000  143,000
original  L3H3             1.49     2.99     3.52     3.65     2.80     2.93     2.90     2.97
original  L3H1             0.64     1.54     2.68     3.56     3.63     4.89     5.59     5.63
seed 1    L4H2             1.46     2.14     2.96     3.49     5.07     5.51     7.44     1.85
seed 1    L4H1             2.84     3.26     3.17     3.08     3.39     3.27     2.20     4.25</pre>

</details>

**Question:** in the original run L3H3 leads first and L3H1 at the end. Did L3H3 lose its job?

<details><summary>Answer</summary>

No. Removing L3H3 costs twice as much at the end (2.97 logits) as at step 2,000 (1.49). It keeps copying, and L3H1 gets better faster.

Seed 1 is different. There the cost of L4H2 falls from 7.44 to 1.85 logits after step 64,000 while that of L4H1 rises
from 2.20 to 4.25. Both runs have a new leader, for different reasons. Look at the absolute numbers before you say
that a job "moved".

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - judge a transplant

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise. There's no code to write.
> ```

Why did the lead in seed 1 change between step 96,000 and step 128,000? Two explanations:

- **The heads changed.** L4H1 learned to write its word more strongly, or L4H2 forgot how to.
- **Their surroundings changed.** The heads write as before, but the rest of the model now responds differently.

A transplant can separate them. We take the model from step 128,000 and give L4H1 and L4H2 their old weights for
reading and writing content from step 96,000 (`W_V`, `b_V` and `W_O`). Everything else stays new, also where the heads
look. Then we remove each head again.

Before you run the cell, write down:

1. Without which head should the patched model do worse, if the heads changed? And if their surroundings changed?
2. The old weights come from a different model. If the patched model does badly, that may simply be because they no longer fit. Which other transplant would show you that?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def transplant(new_model, old_model, layer, heads):
    """A copy of new_model in which these heads have the value and output weights of old_model."""
    patched = copy.deepcopy(new_model)
    new, old = patched.blocks[layer].attn, old_model.blocks[layer].attn
    for head in heads:
        for name in ("W_V", "b_V", "W_O"):
            getattr(new, name).data[head] = getattr(old, name).data[head]
    return patched


old, new = (utils.load_pythia(seed=1, step=step) for step in (96_000, 128_000))
models = {
    "step 96,000": old,
    "step 128,000": new,
    "128,000 with old L4H1, L4H2": transplant(new, old, 4, [1, 2]),
    "128,000 with old L4H0, L4H3": transplant(new, old, 4, [0, 3]),
}
print("right answers                all heads   without L4H1   without L4H2")
for name, model in models.items():
    row = [count_correct(model, prompts, answers)]
    row += [count_correct(model, prompts, answers, [("blocks.4.attn.hook_z", partial(remove_head, head=head))]) for head in (1, 2)]
    print(f"{name:<28} {row[0]:>9}   {row[1]:>12}   {row[2]:>12}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">right answers                all heads   without L4H1   without L4H2
step 96,000                        183            134             43
step 128,000                       193             86            135
128,000 with old L4H1, L4H2        210            150             84
128,000 with old L4H0, L4H3        184             87            122</pre>

</details>

**Question:** which explanation does the table support, and what is the last row for?

<details><summary>Answer</summary>

It supports "the heads changed". At step 128,000 the model does worse without L4H1. With the old weights it does worse
without L4H2 again, just as at step 96,000. The leader follows the weights of the heads, although everything around
them is new.

The last row is the control. It moves the old weights of two heads that hardly matter for this task. The model still works and L4H1 still leads. So old weights as such don't break the model and don't bring L4H2 back.

The control isn't a formality. We first tried the same transplant from step 64,000 into step 143,000. The old leader
came back there too, but the control failed: the old weights of L4H0 and L4H3 alone took the model from 209 right
answers to 54. Over that distance old weights no longer fit, whatever heads they belong to, and the experiment shows
nothing. So we chose two checkpoints right around the crossing.

How far does the result go? The other direction is less clear: with new weights in the old model, only 115 answers are
right, 30 without L4H1 and 41 without L4H2. The new leader is ahead, but the model has suffered. In the original run
the same transplant (step 5,000 into 16,000) also brings the old leader back, and its control holds. In seed 9 the
lead only disappears. In seed 8 the control fails.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Write your own list of words and repeat its beginning. Which word does each checkpoint expect next, and which head does it need for that? Try a shorter list, a rhyme, or a list in which one word appears twice with different words after it.

`utils.load_pythia(seed, step)` loads any other checkpoint of the ten runs. Each one is a download of 28 MB (`seed=0`, the original run) or 53 MB.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_words = "river music teacher window paper garden winter silver market bridge summer kitchen"
my_text = f" {my_words} " + " ".join(my_words.split()[:5])  # the list, then its first five words again
my_tokens = t.tensor([[0] + tokenizer.encode(my_text)])
print("..." + my_text[-45:])
# With a single prompt there is no mean to put in, so we take it from the 256 prompts above.
for step, model in pythia.items():
    _, cache = model.run_with_cache(prompts, names_filter="blocks.4.attn.hook_z")
    mean_z = cache["blocks.4.attn.hook_z"][:, -1].mean(0)
    for label, head in (("all heads", None), ("without L4H1", 1), ("without L4H2", 2)):

        def use_mean(z, hook, head=head):
            z[:, -1, head] = mean_z[head]
            return z

        hooks = [] if head is None else [("blocks.4.attn.hook_z", use_mean)]
        best = last_logits(model, my_tokens, hooks)[0].softmax(-1).topk(3)
        guesses = ", ".join(f"{tokenizer.decode([int(i)])!r} {float(p):.2f}" for p, i in zip(best.values, best.indices))
        print(f"step {step:>7,}  {label:<12}  {guesses}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">...mmer kitchen river music teacher window paper
step  64,000  all heads     ' garden' 0.34, '.' 0.03, ' gardens' 0.03
step  64,000  without L4H1  ' garden' 0.17, '.' 0.07, ',' 0.03
step  64,000  without L4H2  '.' 0.03, ' and' 0.02, ',' 0.01
step 143,000  all heads     ' garden' 0.43, ' building' 0.03, '-' 0.02
step 143,000  without L4H1  ' garden' 0.09, '-' 0.07, '.' 0.05
step 143,000  without L4H2  ' garden' 0.18, ' building' 0.05, ' bed' 0.03</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

| What you can now say | What it rests on |
|---|---|
| Attention at the right place isn't enough for copying. | The rotated values in Part 3: same stripe, wrong word. |
| Two checkpoints with the same score can depend on different heads. | Removing each head at steps 64,000 and 143,000: 13 and 151 right, then 159 and 102. |
| The leading head often changes during training. | A rule fixed in advance, confirmed on separate prompts: 5 of 10 runs on words, 3 of 10 on letters. |
| A new leader doesn't mean that the old one stopped working. | Cost in logits: L3H3 in the original run doubles its cost and still falls behind. |
| In seed 1 the heads themselves changed. | The transplant next to the crossing, and its control. |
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
You find a head with an enormous in-context gain. Someone else finds a head with a faint stripe. Which do you
investigate first? Four of these five experiments use your own circuit, and Q2 uses the trained model. By the end you
should be able to give a counterexample to either shortcut.

Positions start at zero. For your own circuit, unless a question changes them, use three copies of `[0, 1, 2, 3]`, four vocabulary items, strength 1, `beta=12` and output scale 8.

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
## Q2. Two heads fewer · Medium · 3 points

**From the lesson.** At step 143,000 the model of seed 1 gets 209 of 256 prompts right. Without L4H1 it's 102, and without L4H2 it's 159.

**This question changes** the number of heads that are missing. Both are replaced by their means in the same forward pass.

```diff
- hooks = [("blocks.4.attn.hook_z", partial(remove_head, head=1))]
+ hooks = [("blocks.4.attn.hook_z", partial(remove_head, head=head)) for head in (1, 2)]
  count_correct(pythia[143_000], prompts, answers, hooks)
```

How many of the 256 prompts are still right?

**a** below 3 · **b** 3 to 10 · **c** 10 to 40 · **d** 40 to 90 · **e** at least 90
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
    "Q2": Interval("c", points=3),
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
<summary>Reveal - Q2. Two heads fewer</summary>

**Answer c.** **20** of 256 prompts are still right. On the other prompt set it's 27 (of 218 with all heads). At step 64,000 nothing is left on either set.

**The mental model.** The two heads stand in for each other. With one of them gone, the other still pushes the right word up, often far enough to win. With both gone, nobody does that job.

If you chose d, you may have added the two losses: 209 minus 107 minus 50 is 52. That counts as if each prompt depended on one of the two heads only. Removing heads one at a time hides how much they do together.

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

- Remove two heads together before you conclude that neither of them is needed.
- Change a value while keeping the matching keys fixed to distinguish copying from routing.
- Inspect both terms of an improvement score, especially after an ablation.

### Try it yourself - reproduce one result

Can you get Q1 without calling the attention implementation? You only need to know how many sources each scored row can see. Then try a period of 90. What does the score go to?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# Optional check for Q1. The scored rows are 9 to 16, and row i sees i + 1 sources.
rows = np.arange(9, 17)
print("Mean attention on the designated cell", round((1 / (rows + 1)).mean(), 6))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The key runs

These runs rebuild their inputs, so edits to your earlier examples won't change the key.
Each interval and all six pairwise comparisons are checked against the answers above.

<details>
<summary>Help - how should I read this figure?</summary>

From left to right: in Q1 every scored row spreads its attention over more sources than the one before, and the score
is the mean of the bars. In Q2 compare the last bar with the dashed line, which is what you'd expect if the two losses
just added up. The third panel holds the scoring position fixed, and shorter bars mean a better prediction. In the
last panel each downward slope is an apparent learning gain. Compare the endpoints vertically to see whether either
loss actually improved.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

long_tokens = repeat_tokens(9, 3)
chance = prefix_score(induction_pattern(long_tokens, 9, strength=0), 9)
standard = repeat_tokens(4, 3)
late_model = pythia[143_000]
heads_out = {"none": [], "L4H1": [1], "L4H2": [2], "both": [1, 2]}
left = {
    name: count_correct(late_model, prompts, answers, [("blocks.4.attn.hook_z", partial(remove_head, head=h)) for h in heads])
    for name, heads in heads_out.items()
}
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
    "Q2": (left["both"], [3, 10, 40, 90]),
    "Q4": (disagreement, [0.85, 1.20, 1.60, 3.50]),
    "Q5": (icl_gain(ablated[1], 4), [0, 0.5, 2, 5]),
}
for name, (value, _) in interval_runs.items():
    print(f"{name}  {value:.6f}")
print("Q3", {name: round(float(value), 6) for name, value in ranking_runs.items()})
for k, nll in zip((8, 16), ablated, strict=True):
    print(f"Scale {k}  first {nll[:3].mean():.6f}  repeated {nll[4:7].mean():.6f}")
print("Q2", left)
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].bar(range(9, 17), 1 / np.arange(10, 18), color="0.6")
axes[0].axhline(chance, color="C0", label="Q1 score")
axes[0].set(title="Q1 · A stripe by chance", xlabel="Scored row", ylabel="Attention on the designated cell")
axes[0].legend()
axes[1].bar(list(left), list(left.values()), color=["0.6", "C0", "C1", "C3"])
axes[1].axhline(left["L4H1"] + left["L4H2"] - left["none"], color="black", ls="--", label="if the losses added up")
axes[1].set(title="Q2 · Two heads fewer", xlabel="Heads removed", ylabel="Right (of 256)")
axes[1].legend()
panels = axes[1:]
row_losses = {**ranking_runs, "Q4 clash": disagreement}
panels[1].barh(list(row_losses), list(row_losses.values()), color=["C0", "C3", "C2", "0.6", "C1"])
panels[1].set(title="Q3, Q4 · Which token gets the write?", xlabel="Loss at position 8 (nats)")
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

Parts 1 to 3 study a circuit with one-hot keys and values that we set by hand. They show that such a circuit is enough
for copying, not that training finds it. We don't follow the *birth* of induction heads here. Our first useful
checkpoint is step 2,000, and by then the heads exist.

About Part 4:

- **One model size and one task.** All ten runs are the same tiny model, and it copies random words. We didn't test larger models this way.
- **The word list came late.** Our first plan drew tokens from the whole vocabulary. After four runs we saw that some
  tokens (single bytes, pieces of other scripts, word stems) end training with output weights 3 to 13 times the usual
  size. There are 299 to 1,955 of them in each of the nine extra runs. Prompts with such tokens had margins of up to
  1,800 logits and decided the averages, so we switched to ordinary words. With the first list the rule finds one
  change and four runs without, and five runs can't be judged. The rule itself stayed the same.
- **Two ways to remove a head.** The rule was fixed for a different intervention: exchange the head's attention
  between the right and a wrong word. We also asked for a 95% interval that excludes zero. All ten verdicts are the
  same as with your version.
- **Copying letters looks different.** The three runs that change their leader on letters (the original, seeds 4 and
  9) also change it on words. In seeds 3 and 4 the leading head for letters isn't even the one for words. On words the
  original run gets better while its leader changes. On prompts where it has to pick one of two letters by their
  labels, it gets worse: from 128 to 121 right out of 128, and from 125 to 102 with other letters. Seed 1 shows the
  turn to L4H2 on letters too, but weaker. On both letter sets L4H2 leads only from step 64,000 to step 80,000.

## Open questions

- Freeze L4H2 of seed 1 at step 96,000 and go on training. Does L4H1 still take over?
- Several heads can copy from step 2,000 on. What decides who leads: chance, or something you could read from the weights early?
- Pythia-70M has ten runs as well. Does the leader change as often there?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further Reading

- [Olsson et al.: In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) — empirical phase changes and induction-circuit evidence.
- [Biderman et al.: Pythia](https://arxiv.org/abs/2304.01373), the models and their training checkpoints (Apache 2.0).
- [van der Wal et al.: PolyPythias](https://arxiv.org/abs/2503.09543), the nine extra training runs of Part 4 (Apache 2.0).
- [Tigges et al.: LLM Circuit Analyses Are Consistent Across Training and Scale](https://arxiv.org/abs/2407.10827) follows circuits through training in larger Pythia models. Heads come and go there too, while the algorithm stays.
- The change of leader in the original run was first seen in the Dynamics notebook of the ARENA-V study package. We measured everything here again and use none of its data.
- [ARENA induction circuits](https://arena-chapter1-transformer-interp.streamlit.app/) — model-hook implementation background.
'''
