# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "What changed?",
        "icon": "1-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Shared and changed features",
        "icon": "2-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "When does the answer flip?",
        "icon": "3-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Which component caused the change?",
        "icon": "4-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Held-out Quiz",
        "icon": "bullseye",
        "subtitle": "(20%)"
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
# [17.3] Fine-Tuning Diffs and Capability Emergence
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
By the end of this notebook, you will have shown that a discrete capability jump can arise from a smooth component update, using paired checkpoint differences, sparse reconstruction and causal component replacement against a nuisance-component control.

Here is a small capability puzzle. An input contains three signs, $(a,b,c)\in\{-1,+1\}^3$. Predict whether $a$
and $b$ agree: the target sign is $y=ab$. A model initially prefers the individual signs; a later version uses
their product. If accuracy jumps between two saved versions, did a new feature suddenly appear, did an
existing feature gain readout weight, or did the scoring threshold hide a gradual change?

We will inspect every one of the eight inputs, so this is an **exhaustive finite-domain analytic study**, with no train/test claim. Checkpoints are specified by an interpolation coefficient, not obtained by fine-tuning. That controlled setting makes the causal question exactly answerable while exposing traps that matter when comparing real Pythia checkpoints or before/after a fine-tune.

Here you build the diffing, paired sparse-coding and patching tools that a pinned native study must supply with real arrays. Allow 90–120 minutes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [17.1] Grokking and Checkpoint Archaeology on Modular Addition.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ What changed?

> ##### Learning Objectives
>
> - Compute parameter and activation differences with matched checkpoint identities and example ordering.

### 2️⃣ Shared and changed features

> ##### Learning Objectives
>
> - Infer a sparse shared code for paired activations using a fixed dictionary, and measure reconstruction failure.

### 3️⃣ When does the answer flip?

> ##### Learning Objectives
>
> - Separate continuous logit margins from a discrete capability score across constructed checkpoints.

### 4️⃣ Which component caused the change?

> ##### Learning Objectives
>
> - Replace one component at a time and compare task improvement to an equal-size nuisance intervention.

### 🎯 Held-out Quiz

You've already seen every input. Now predict what happens when we change the checkpoint grid, break the link
between paired codes and split a single contribution in two.

> ##### Learning Objectives
>
> - Predict when a measurement changes even though the underlying scores stay fixed
> - Quantify the interaction between an activation change and a readout change

### ☆ Bonus

Consider which parts of the exercise would need new evidence from a real fine-tune or a learned dictionary.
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
section = "part3_finetuning_diffs_emergence"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part3_finetuning_diffs_emergence.tests as tests
import part3_finetuning_diffs_emergence.utils as utils
MAIN = __name__ == "__main__"
np.set_printoptions(precision=4, suppress=True)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ What changed?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Checkpoint differencing requires the same parameter name, tensor axes, vocabulary and basis. Subtracting unrelated initializations may measure a coordinate choice. Likewise, activation row $i$ must correspond to the same input and token position in both checkpoints.

For this organism the hidden vector is $h=(a,b,ab,c)$ and the scalar score is $s=h^\top w$. A positive score
predicts $+1$. The signed margin $m=ys$ is positive exactly when the prediction is correct (we count zero as
incorrect to make the tie rule explicit). Our constructed checkpoints will change both the product feature’s
amplitude and its output weight. We keep those two operations separate so you can determine what each diff
measures.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `parameter_diff`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Subtract matching before/after parameter dictionaries. Require identical keys and shapes; never silently omit a missing tensor. Return new arrays.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def parameter_diff(before, after):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if before.keys() != after.keys():
        raise ValueError("Checkpoint keys differ")
    if any(before[k].shape != after[k].shape for k in before):
        raise ValueError("Checkpoint shapes differ")
    return {k: after[k] - before[k] for k in before}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_parameter_diff(parameter_diff)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Check identities before numerical subtraction.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">w: [1,2] → [3,1] gives delta [2,-1].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `relative_change`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return ||after-before||F / ||before||F. A zero reference has no relative scale: return NaN, including the both-zero case.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def relative_change(before, after):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    denom = np.linalg.norm(before)
    return float(np.linalg.norm(after-before)/denom) if denom else float("nan")
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_relative_change(relative_change)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Do not hide an undefined relative change behind an arbitrary epsilon.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">[3,4] → [6,8] gives relative change 1; zero reference gives NaN.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `activation_difference`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Align paired [examples,features] arrays by exact ordered example IDs, then return after-before. Reject a reordered or duplicated ID list rather than pretending rows match.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def activation_difference(before, after, before_ids, after_ids):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if list(before_ids) != list(after_ids) or len(set(before_ids)) != len(before_ids):
        raise ValueError("Require matching unique ordered examples")
    if before.shape != after.shape or len(before_ids) != len(before):
        raise ValueError("Paired activation shape mismatch")
    return after-before
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_activation_difference(activation_difference)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

A wrong row order creates a large but meaningless diff.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Matched arrays separated by 2 give a matrix of 2s; reordered IDs fail.</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

inputs = np.array(list(product([-1.,1.],repeat=3)))
a,b,c = inputs.T
targets = a*b
base_hidden = np.column_stack([a,b,.25*a*b,c])
late_hidden = np.column_stack([a,b,a*b,c])
example_ids = [f"{int(x):+d}/{int(y):+d}/{int(z):+d}" for x,y,z in inputs]
delta_hidden = activation_difference(base_hidden,late_hidden,example_ids,example_ids)
print("input         target   delta(product feature)")
for eid,y,d in zip(example_ids,targets,delta_hidden[:,2]):
    print(eid, f"{y:+.0f}", f"{d:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Only the product-feature column changes, by +.75 when the target is +1 and -.75 when it is -1. The input coordinates and nuisance sign are unchanged. This is a known-basis organism: a real model diff must establish feature alignment rather than assume neuron indices mean the same thing.

</details>

## Summary of 1️⃣

Parameter movement is not behavior. Row-aligned activation differences tell us which finite examples changed, but still do not establish whether the readout uses that change.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Shared and changed features
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A crosscoder reads activations from multiple sites and reconstructs multiple sites from a shared sparse latent. We will build the **paired reconstruction calculation**, with an explicitly supplied dictionary, rather than pretend to discover semantic features with a trained crosscoder.

Concatenate matched activations $X=[H_0\;H_1]\in\mathbb R^{n\times 2d}$. For dictionary rows
$D\in\mathbb R^{k\times 2d}$ infer signed codes $Z$ by minimizing $\frac12\|ZD-X\|_F^2+\lambda\|Z\|_1$. This
convex fixed-dictionary coding problem admits iterative soft thresholding:
$Z\leftarrow S_{\eta\lambda}(Z-\eta(ZD-X)D^\top)$ with $\eta\le1/\|D\|_2^2$. Learned crosscoders have
additional encoder, decoder and optimization choices; signed ISTA here is a transparent bridge, not their full
implementation.

Our dictionary contains paired axes for the known components. The product axis has unequal before/after amplitude, so the shared latent can explain a changed readout channel without needing unrelated dictionaries at each checkpoint. A deliberately wrong pairing is our reconstruction control.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `paired_stack`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Concatenate matched [n,d] before/after activations along features to [n,2d]. Require equal shapes. Do not stack examples.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def paired_stack(before, after):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if before.shape != after.shape:
        raise ValueError("Paired activations must have equal shapes")
    return np.concatenate([before,after],axis=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_paired_stack(paired_stack)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The same latent code reconstructs both checkpoint feature blocks.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">[[1,2]] and [[3,4]] become [[1,2,3,4]].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `soft_threshold`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement signed soft thresholding Sλ(x)=sign(x) max(|x|-λ,0), elementwise. Reject negative penalties.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def soft_threshold(x, penalty):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if penalty < 0:
        raise ValueError("Penalty must be nonnegative")
    return np.sign(x)*np.maximum(np.abs(x)-penalty,0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_soft_threshold(soft_threshold)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Negative codes are allowed in this teaching variant. ReLU alone is the wrong proximal operator.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">[-2,-.2,0,.2,2] with penalty .5 gives [-1.5,0,0,0,1.5].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `infer_codes`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Run fixed-dictionary ISTA from zeros for a fixed number of iterations. X is [n,m], dictionary [k,m]. Use the spectral-norm step and return [n,k]. A zero dictionary returns zero codes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def infer_codes(x, dictionary, penalty=.05, steps=200):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    lipschitz = np.linalg.norm(dictionary,ord=2)**2
    z = np.zeros((len(x),len(dictionary)))
    if lipschitz == 0:
        return z
    eta = 1/lipschitz
    for _ in range(steps):
        grad = (z@dictionary-x)@dictionary.T
        z = soft_threshold(z-eta*grad, eta*penalty)
    return z
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_infer_codes(infer_codes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The gradient has shape [n,k]. For D=2I the analytic solution is soft_threshold(2X,λ)/4.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">For X=[2,-1,.01], D=I, λ=.1: codes [1.9,-.9,0].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `reconstruct_pair`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Reconstruct ZD and split the feature columns into two equal blocks. Return both [n,d] reconstructions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def reconstruct_pair(codes, dictionary):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    joint = codes@dictionary
    if joint.shape[1] % 2:
        raise ValueError("Paired feature blocks must have equal width")
    return tuple(np.split(joint,2,axis=1))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_reconstruct_pair(reconstruct_pair)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Split reconstructed columns, not latent columns.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Codes [2,3] and paired diagonal dictionary give [2,3] and [8,15].</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

joint = paired_stack(base_hidden,late_hidden)
dictionary = np.concatenate([np.diag([1,1,.25,1]), np.eye(4)],axis=1)
codes = infer_codes(joint,dictionary,penalty=.05)
rec0,rec1 = reconstruct_pair(codes,dictionary)
wrong_joint = paired_stack(base_hidden,late_hidden[::-1])
wrong_codes = infer_codes(wrong_joint,dictionary,penalty=.05)
print("paired reconstruction MSE",round(float(np.mean((codes@dictionary-joint)**2)),6))
print("wrong-pair reconstruction MSE",round(float(np.mean((wrong_codes@dictionary-wrong_joint)**2)),6))
fig,axes=plt.subplots(1,2,figsize=(10,3))
for ax,arr,title in zip(axes,[codes@dictionary-joint,wrong_codes@dictionary-wrong_joint],["Aligned pairs residual", "Reversed rows control residual"]):
    im=ax.imshow(arr,vmin=-1,vmax=1,cmap="coolwarm",aspect="auto")
    ax.set(title=title,xlabel="Before features | after features",ylabel="Ordered finite input")
fig.colorbar(im,ax=list(axes),label="Reconstruction residual")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/paired_sparse_coding.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The correct paired dictionary reconstructs both sites with small shrinkage residuals. Reversing the after rows
violates the dictionary’s assumed relationship: a shared code cannot explain both signs simultaneously. This
detects a data-alignment problem, not learned semantic feature validity. With a more flexible dictionary even
the wrong pairing could reconstruct; reconstruction alone does not certify causal meaning.

</details>

## Summary of 2️⃣

You implemented a sparse inference objective and tested its exact orthogonal-dictionary solution. A learned crosscoder would additionally need train/DEV feature selection, decoder normalization, reconstruction baselines and causal feature interventions.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ When does the answer flip?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
An exact-match capability is a thresholded measurement. If every model margin grows smoothly, accuracy can still change in discrete steps when different examples cross zero. Inspect the full margin distribution, not only its mean or accuracy.

At coordinate $g\in[0,1]$, set $H_g[:,2]=(.25+.75g)ab$ and $w_g=(.4,.4,2g,.15)$. Score $s_g=H_gw_g$. This is a **chosen
smooth path through models**. It is not evidence that training follows the path, that capabilities are never
abrupt, or that a given Pythia capability emerges at these coordinates. Here it supplies an exactly
controllable counterexample to one naive inference from a staircase plot.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `signed_margins`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return signed margins y*(H@w), one per example. The target signs must be ±1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def signed_margins(hidden, readout, targets):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not np.isin(targets,[-1,1]).all():
        raise ValueError("Use signed labels")
    return targets*(hidden@readout)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_signed_margins(signed_margins)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The score itself is not a margin until multiplied by the correct target sign.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Scores [4,1] and labels [1,-1] give margins [4,-1].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `capability_accuracy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return the fraction of strictly positive signed margins. A zero margin is counted as incorrect under our frozen tie rule.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def capability_accuracy(margins):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return float(np.mean(np.asarray(margins)>0))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_capability_accuracy(capability_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Use >0, not >=0.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Margins [-1,0,1,2] give accuracy .5.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `threshold_crossing`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return the earliest provided coordinate reaching a prespecified capability threshold; None means it never reaches it. Do not interpolate across a discrete accuracy jump.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def threshold_crossing(coordinates, accuracies, threshold=.9):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    hits=np.flatnonzero(np.asarray(accuracies)>=threshold)
    return coordinates[int(hits[0])] if len(hits) else None
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_threshold_crossing(threshold_crossing)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The checkpoint spacing bounds temporal resolution even for real optimization steps.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">[.5,.75,1] at [0,.2,.5] first reaches .9 at .5.</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

coordinates = np.linspace(0,1,21)
history, margin_history = [], []
for g in coordinates:
    hidden=np.column_stack([a,b,(.25+.75*g)*a*b,c])
    readout=np.array([.4,.4,2*g,.15])
    margins=signed_margins(hidden,readout,targets)
    history.append(capability_accuracy(margins));margin_history.append(margins)
margin_history=np.array(margin_history)
print("accuracy at g=0,.25,.5,.75,1:",np.array(history)[[0,5,10,15,20]])
print("first coordinate at accuracy >= .9:",threshold_crossing(coordinates,history))
fig,axes=plt.subplots(1,2,figsize=(10,3))
axes[0].plot(coordinates,margin_history,alpha=.6)
axes[0].axhline(0,color="black",ls="--",label="Decision boundary")
axes[0].set(xlabel="Chosen model coordinate g",ylabel="Signed logit margin",title="Smooth score changes");axes[0].legend()
axes[1].step(coordinates,history,where="post",label="Product-task accuracy")
axes[1].axhline(.5,color="gray",ls="--",label="Balanced constant baseline")
axes[1].set(xlabel="Chosen model coordinate g",ylabel="Finite-domain accuracy",title="Discrete capability score");axes[1].legend()
utils.finish_figure(fig)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/capability_threshold.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The line plot and staircase describe the same eight examples. Accuracy discards the size of a correct or incorrect margin. Requiring 90% on eight cases means requiring all eight, so the threshold choice and example count jointly affect the apparent onset. Checkpoint density would also affect onset resolution. None of this supplies a real training trajectory.

</details>

## Summary of 3️⃣

A capability plot needs continuous metrics, denominator, tie rule and a predeclared onset definition. A discrete jump alone does not identify a new mechanism.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Which component caused the change?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Replacing one late component by its early value tests whether the late component is needed **in the late context**. Restoring one early component tests sufficiency **in the early context**. Interactions and compensation mean those two effects need not agree, and one-component effects do not automatically sum to the total change.

Define a component contribution as $C_{ij}=H_{ij}w_j$. Replacement acts on this contribution directly; this is an exact additive model organism. In a transformer, weight replacement can alter downstream activations, so rerun the complete forward pass and record whether your intervention replaces weights, cached activations or outputs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `component_patch`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Given recipient and donor contribution arrays [n,components], return recipient total scores after replacing one component column from donor. Leave both arrays unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def component_patch(recipient, donor, component):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    patched=recipient.copy()
    patched[:,component]=donor[:,component]
    return patched.sum(axis=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_component_patch(component_patch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Copy before assignment. The output is total score, not patched contributions.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Replacing column0 of [[1,2],[3,4]] with [9,7] yields totals [11,11].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patch_effects`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return late accuracy minus patched-late accuracy for each component, using early contributions as donor. The result is a necessity loss in accuracy units.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patch_effects(early, late, targets):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    clean=capability_accuracy(targets*late.sum(axis=1))
    return np.array([clean-capability_accuracy(targets*component_patch(late,early,j)) for j in range(late.shape[1])])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patch_effects(patch_effects)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Use the same label vector and tie rule in clean and patched conditions.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Only useful component: necessity losses [1,0].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which of the four columns will have the largest necessity effect at g=1? Will its activation-difference norm or its weight difference alone give the same causal answer?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

early_readout=np.array([.4,.4,0.,.15]); late_readout=np.array([.4,.4,2.,.15])
early_contrib=base_hidden*early_readout;late_contrib=late_hidden*late_readout
effects=patch_effects(early_contrib,late_contrib,targets)
print("necessity accuracy losses [a,b,product,nuisance]:",effects)
print("late accuracy:",capability_accuracy(targets*late_contrib.sum(axis=1)))
fig,axes=plt.subplots(1,2,figsize=(11,3))
axes[0].bar(["a","b","ab","c control"],effects)
axes[0].set(xlabel="Replaced late component",ylabel="Accuracy drop",title="One-component replacement")
axes[1].bar(["activation ab","weight ab","both ab","nuisance"],[
 capability_accuracy(signed_margins(late_hidden,late_readout,targets))-capability_accuracy(signed_margins(base_hidden,late_readout,targets)),
 capability_accuracy(signed_margins(late_hidden,late_readout,targets))-capability_accuracy(signed_margins(late_hidden,early_readout,targets)),effects[2],effects[3]])
axes[1].set(xlabel="Early values restored in late context",ylabel="Accuracy drop",title="Activation and readout are distinct interventions")
axes[1].tick_params(axis="x",rotation=15)
utils.finish_figure(fig)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/component_diff_signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Reference measurement</summary>

<pre style="white-space: pre-wrap">aligned paired reconstruction MSE .000763
reversed-pair reconstruction MSE .750294
accuracy at g=0,.25,.5,.75,1: [.5,.75,.75,1,1]
first saved coordinate at accuracy ≥ .9: .65
late accuracy 1.0
component necessity losses [a,b,ab,c]: [0,0,.5,0]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Increase the nuisance readout from .15 to 1.5 in **both** early and late models. Forecast whether the product component still gives perfect late accuracy, then rerun the controlled patch chart. This changes the competing computation, rather than merely replicating the same fixture with a new seed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

nuisance_weight=1.5
play_early=early_contrib.copy();play_late=late_contrib.copy()
play_early[:,3]=c*nuisance_weight;play_late[:,3]=c*nuisance_weight
print("changed-condition late accuracy",capability_accuracy(targets*play_late.sum(axis=1)))
print("changed-condition patch losses",patch_effects(play_early,play_late,targets))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Interpreting the result

The product component improves the task because it changes signed margins in the correct direction for every
input. The nuisance component can have a large parameter norm and no checkpoint difference; if it is already
present in both checkpoints, replacing it with its early value is a no-op. This is why a matched
unchanged-component control is useful, and why norm rankings are not causal attribution.

### Native fine-tuning and Pythia bridge

For each real checkpoint, pin model/tokenizer revision, fine-tune adapter merge state, parameter names, cached
sites and ordered prompts. Save logits and continuous target margins on a frozen task with paraphrase and
answer-frequency controls. Use `parameter_diff` and row-checked `activation_difference` first. A learned
paired sparse dictionary additionally needs its own TRAIN/DEV data, decoder normalization, feature stability
and reconstruction baselines; our fixed dictionary does not establish feature discovery.

Test an attributed layer/head by rerunning exact before/after component replacements. Include equal-size
unrelated components and both noising and denoising directions. A small factual task can show memorization,
prompting sensitivity or output bias; a claim of general capability emergence requires a broader frozen
evaluation. These are pending native experiments, not gaps filled by the analytic organism.

**Anomaly hunt:** suppose the largest weight delta has zero patch effect. Is the feature inactive, redundant, or canceled downstream? Propose one intervention that distinguishes the possibilities.

## Summary of 4️⃣

A change is causally important only relative to an intervention, data, recipient context and metric. Your necessity chart states all four.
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
You saw every one of the eight sign triples. What's held out here is the **change to the experiment**.
Can you predict which measurements move when we change how we save, reconstruct or patch a checkpoint?

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

Use the original setup, including the 0.15 nuisance weight, unless a question changes it. Each question starts
again from that setup. A margin of zero counts as wrong. Write one sentence per answer naming a result you used.
Try all five before running any of the changes.

The four interval questions are worth 17 points altogether. Only the exact interval scores. The last question earns one
point per correctly ordered pair, for a total of 20 points. The score stays in your notebook.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Save six checkpoints &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you first recorded at least 90% accuracy at $g=0.65$ on a grid with spacing 0.05.

**This question changes** how often you save a model. Keep the same smooth path and the same eight inputs.

```diff
- coordinates = np.linspace(0, 1, 21)
+ coordinates = np.linspace(0, 1, 6)
  # Recompute history on this grid.
  threshold_crossing(coordinates, history)
```

**At which saved coordinate do you first record at least 90% accuracy?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.40 | 0.40 to 0.60 | 0.60 to 0.75 | 0.75 to 0.90 | 0.90 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Give each side its own codes &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** Part 2's four dictionary rows each wrote to both checkpoints. Reversing the late rows
raised reconstruction MSE from 0.000763 to 0.750294.

**This question changes** the dictionary. Give each of the eight concatenated coordinates its own axis. Keep the
late examples in the **wrong** order and use the same penalty.

```diff
- dictionary = np.concatenate([np.diag([1, 1, .25, 1]), np.eye(4)], axis=1)
+ dictionary = np.eye(8)
  wrong_codes = infer_codes(wrong_joint, dictionary, penalty=.05)
  np.mean((wrong_codes @ dictionary - wrong_joint)**2)
```

**What is the MSE on the reversed pairs now?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.10 | 0.10 to 0.40 | 0.40 to 0.70 | 0.70 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Silence the nuisance sign &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 4, restoring the early product contribution cost 0.50 accuracy. Restoring the
unchanged nuisance contribution cost zero.

**This question changes** the nuisance weight to zero in **both** checkpoints. Now repeat the product swap.

```diff
- patch_effects(early_contrib, late_contrib, targets)[2]
+ quiet_early, quiet_late = early_contrib.copy(), late_contrib.copy()
+ quiet_early[:, 3] = quiet_late[:, 3] = 0
+ patch_effects(quiet_early, quiet_late, targets)[2]
```

**How much accuracy does the product swap cost?** Subtract the patched accuracy from the clean accuracy.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.30 | 0.30 to 0.45 | 0.45 to 0.70 | 0.70 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Cross two checkpoints &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** Changing the whole product contribution changes both the activation and its readout.
On the smooth path the activation is $(0.25+0.75g)ab$ and its weight is $2g$.

**This question changes** which checkpoints supply those two factors. Take the first example, $(-1,-1,-1)$.
Call $g=0.2$ early and $g=0.8$ late. Write $M_{EL}$ for its signed margin with the early hidden state and the
late readout, and likewise for the other three combinations.

```diff
- margins = signed_margins(hidden, readout, targets)
+ def H(g):
+     return np.column_stack([a, b, (.25 + .75 * g) * targets, c])
+ def W(g):
+     return np.array([.4, .4, 2 * g, .15])
+ M_EE = signed_margins(H(.2), W(.2), targets)[0]
+ M_EL = signed_margins(H(.2), W(.8), targets)[0]
+ M_LE = signed_margins(H(.8), W(.2), targets)[0]
+ M_LL = signed_margins(H(.8), W(.8), targets)[0]
```

You try to explain the joint gain $M_{LL}-M_{EE}$ by adding the two gains measured separately from early,
$(M_{LE}-M_{EE})+(M_{EL}-M_{EE})$. **What fraction of the joint gain does that sum miss?**
Subtract the sum from the joint gain, then divide by the joint gain.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.35 | 0.35 to 0.55 | 0.55 to 0.80 | 0.80 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Split a component in two &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The late model gives the right answer on all eight inputs. Its product column contributes $2ab$.

**This question changes** how that contribution is divided between two columns. Both columns are zero early.
Keep their late sum fixed. Swap only the **first** product column back to its early value.

```diff
- patch_effects(early_contrib, late_contrib, targets)[2]
+ early = np.column_stack([early_contrib, np.zeros(8)])
+ late = np.column_stack([late_contrib, (2 - share) * targets])
+ late[:, 2] = share * targets
+ patch_effects(early, late, targets)[2]
```

| Run | First weight (`share`) | Second weight |
|---|---:|---:|
| A | 2 | 0 |
| B | 1 | 1 |
| C | 1.5 | 0.5 |

**Rank the three accuracy drops from smallest to largest.** Use `<` between different drops and `=` for drops
within 0.01 of each other.

## Your answers

Use `a` to `e` for Q1–Q4 and a ranking for Q5. Give one reason for each, drawing on a result from the lesson.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run it once you've written all five predictions and reasons.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking

    quiz = Quiz({
        "Q1": Interval("d", points=3),
        "Q2": Interval("a", points=4),
        "Q3": Interval("e", points=5),
        "Q4": Interval("c", points=5),
        "Q5": Ranking("B < C < A"),
    })
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

The runs below are deterministic. They use all eight inputs, except Q4 which asks about one named input.
There is no random seed.

<details>
<summary>Reveal Q1 · Save six checkpoints</summary>

**Answer d.** The six accuracies are 0.50, 0.75, 0.75, 0.875, 1 and 1. We first record 90% or better at **0.80**.

**The mental model.** Part 3 requires all eight cases to pass. At $g=0.6$ the worst margin is still $-0.11$.
By $g=0.8$ it's $+0.41$. The model follows exactly the same path, but we no longer have a checkpoint at 0.65.

If you chose c, you may have rounded 0.65 to the nearest saved checkpoint. We need the first *passing* one.
</details>

<details>
<summary>Reveal Q2 · Give each side its own codes</summary>

**Answer a.** With the identity dictionary the MSE is **0.002500** for both aligned and reversed pairs.

**The mental model.** Part 2's shared rows force a code to explain both sides at once. An identity dictionary
lets each coordinate choose its own code. Every absolute input exceeds 0.05, so soft thresholding shrinks
each coordinate by exactly 0.05. Its squared error is $0.05^2$ whichever example it came from.

If you chose e, you expected the reversed-pair alarm from Part 2 to survive. Look at what made that alarm
possible. We removed every constraint that connects the two sides.
</details>

<details>
<summary>Reveal Q3 · Silence the nuisance sign</summary>

**Answer e.** The drop is **0.75**. All eight examples start correct, and only two survive the product swap.

**The mental model.** After the swap the score is $0.4(a+b)$. The two examples with $a=b=1$ are correct.
The two with $a=b=-1$ are wrong. The four mixed-sign cases tie at zero, and Part 3's strict rule counts
all four as wrong. With the original nuisance sign, two of those ties went our way.

If you chose d because replacing the nuisance column had zero effect in Part 4, remember what was replaced.
Swapping two identical columns leaves the model alone. Silencing both changes the context of the product swap.
</details>

<details>
<summary>Reveal Q4 · Cross two checkpoints</summary>

**Answer c.** We miss **0.45** of the joint gain.

| Hidden state | Early readout | Late readout |
|---|---:|---:|
| Early | −0.79 | −0.31 |
| Late | −0.61 | +0.41 |

**The mental model.** Part 4 distinguished the activation from the weight that reads it. Here the two separate
gains are $0.18$ and $0.48$. Together the changes gain $1.20$. The missing $0.54$ is the product of the
two increments, $(0.85-0.40)(1.60-0.40)$. Divide by 1.20 to get 0.45.

If you chose a because the final score adds up four contributions, look *inside* the product contribution.
Its two factors multiply. Only their joint update flips this example.
</details>

<details>
<summary>Reveal Q5 · Split a component in two</summary>

**Answer `B < C < A`.** The drops are **0, 0.25 and 0.50** respectively. All three clean models score 1.

**The mental model.** Part 3's worst background margin is $-0.95$. B still supplies a full unit of positive
margin after the swap, so every example survives. C keeps half a unit, enough for six cases. A keeps nothing
and falls back to the original four correct answers.

If you chose a three-way tie because the models give identical scores, you tracked the clean computation
correctly. Which part survives the intervention depends on where we drew the component boundary.
</details>

## Try it yourself - reproduce one result

In Q3, how many of the mistakes sit exactly on the decision boundary? Change `tie_credit` to 0.5 to give
half credit for each tie. Compare the drop with the strict rule. This cell leaves the quiz rules alone.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tie_credit = 0.0
play_quiet = late_contrib.copy()
play_quiet[:, 3] = 0
play_margins = targets * component_patch(play_quiet, early_contrib, 2)
print("Patched margins:", play_margins)
play_score = capability_accuracy(play_margins) + tie_credit * np.mean(play_margins == 0)
print("Accuracy drop:", capability_accuracy(targets * play_quiet.sum(axis=1)) - play_score)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

Use your functions to rebuild all five answers. The last lines check the written key against the measurements.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    def quiz_hidden(g):
        return np.column_stack([a, b, (.25 + .75 * g) * targets, c])


    def quiz_readout(g):
        return np.array([.4, .4, 2 * g, .15])


    # Q1. Keep the path fixed and change the observation grid.
    coarse_g = np.linspace(0, 1, 6)
    coarse_margins = np.array([signed_margins(quiz_hidden(g), quiz_readout(g), targets) for g in coarse_g])
    coarse_acc = [capability_accuracy(m) for m in coarse_margins]
    q1 = threshold_crossing(coarse_g, coarse_acc)
    print("Q1  Accuracy:", coarse_acc, "  Worst margin:", coarse_margins.min(axis=1), "  First pass:", q1)

    # Q2. Compare the two dictionaries on the very same pairings.
    def quiz_mse(pair, axes):
        z = infer_codes(pair, axes, penalty=.05)
        return float(np.mean((z @ axes - pair) ** 2))


    quiz_pairs = [paired_stack(base_hidden, h) for h in (late_hidden, late_hidden[::-1])]
    mse_shared = [quiz_mse(pair, dictionary) for pair in quiz_pairs]
    mse_separate = [quiz_mse(pair, np.eye(8)) for pair in quiz_pairs]
    q2 = mse_separate[1]
    for label, pair in [("Shared", mse_shared), ("Separate", mse_separate)]:
        print(f"Q2  {label} axes, aligned MSE {pair[0]:.6f}, reversed MSE {pair[1]:.6f}")

    # Q3. The two nuisance columns are still identical, but now both are silent.
    quiet_early, quiet_late = early_contrib.copy(), late_contrib.copy()
    quiet_early[:, 3] = quiet_late[:, 3] = 0
    q3 = patch_effects(quiet_early, quiet_late, targets)[2]
    quiet_margins = targets * component_patch(quiet_late, quiet_early, 2)
    print(f"Q3  {int((quiet_margins > 0).sum())} correct, {int((quiet_margins == 0).sum())} ties after swap, drop {q3:.3f}")

    # Q4. Cross hidden states (rows) with readouts (columns) on the first input.
    crossed = np.array([
        [signed_margins(quiz_hidden(h), quiz_readout(w), targets)[0] for w in (.2, .8)]
        for h in (.2, .8)
    ])
    joint_gain = crossed[1, 1] - crossed[0, 0]
    separate_gain = (crossed[1, 0] - crossed[0, 0]) + (crossed[0, 1] - crossed[0, 0])
    q4 = (joint_gain - separate_gain) / joint_gain
    print("Q4  Signed margins by hidden state and readout:\n", crossed)
    print(f"    Joint gain {joint_gain:.2f}, separate gains sum to {separate_gain:.2f}, fraction missed {q4:.3f}")

    # Q5. Check every clean score before attributing the accuracy drop.
    split_early = np.column_stack([early_contrib, np.zeros(len(targets))])
    drops = {}
    for name, share in {"A": 2., "B": 1., "C": 1.5}.items():
        split_late = np.column_stack([late_contrib, (2 - share) * targets])
        split_late[:, 2] = share * targets
        np.testing.assert_allclose(split_late.sum(axis=1), late_contrib.sum(axis=1))
        drops[name] = float(patch_effects(split_early, split_late, targets)[2])
    print("Q5  Accuracy drops:", drops)

    blue, amber, grey = "#18629b", "#bb5019", "#64748b"
    fig, panels = plt.subplot_mosaic([["grid", "grid", "pair"], ["quiet", "cross", "split"]],
                                    figsize=(13, 7), layout="constrained")
    ax = panels["grid"]
    ax.step(coordinates, history, where="post", color=blue, label="21 checkpoints")
    ax.step(coarse_g, coarse_acc, where="post", marker="o", color=amber, label="6 checkpoints")
    ax.axhline(.9, color=grey, ls="--", label="90% threshold")
    ax.set(title="Q1 · Same path, different sampling", xlabel="Checkpoint coordinate g", ylabel="Accuracy on eight inputs")
    ax.legend(loc="lower right")

    ax = panels["pair"]
    for offset, vals, color, name in [(-.18, mse_shared, blue, "Shared"), (.18, mse_separate, amber, "Separate")]:
        ax.bar(np.arange(2) + offset, vals, width=.36, color=color, label=name)
    ax.set_xticks([0, 1], ["Aligned", "Reversed"])
    ax.set(title="Q2 · When does pairing matter?", xlabel="Late rows", ylabel="MSE (log scale)", yscale="log", ylim=(1e-4, 2))
    ax.legend(loc="upper left")

    ax = panels["quiet"]
    bars = ax.bar(["0.15", "0"], [effects[2], q3], color=[blue, amber])
    ax.bar_label(bars, fmt="%.2f")
    ax.set(title="Q3 · Silencing the nuisance sign", xlabel="Nuisance weight", ylabel="Accuracy drop", ylim=(0, 1))

    ax = panels["cross"]
    ax.imshow(crossed, cmap="RdBu", vmin=-.8, vmax=.8, aspect="auto")
    for (i, j), margin in np.ndenumerate(crossed):
        ax.text(j, i, f"{margin:+.2f}", ha="center", va="center", fontsize=13,
                color="white" if abs(margin) > .55 else "black")
    ax.set_xticks([0, 1], ["Early", "Late"])
    ax.set_yticks([0, 1], ["Early", "Late"])
    ax.set(title="Q4 · Signed margin for (−1, −1, −1)", xlabel="Readout", ylabel="Hidden state")

    ax = panels["split"]
    bars = ax.bar(["A · 0", "B · 1", "C · 0.5"], list(drops.values()), color=blue)
    ax.bar_label(bars, fmt="%.2f")
    ax.set(title="Q5 · Split the same contribution", xlabel="Run and surviving product weight",
           ylabel="Accuracy drop", ylim=(0, .65))
    plt.show()

    for name, value, edges in [
        ("Q1", q1, [.40, .60, .75, .90]),
        ("Q2", q2, [.01, .10, .40, .70]),
        ("Q3", q3, [.10, .30, .45, .70]),
        ("Q4", q4, [.15, .35, .55, .80]),
    ]:
        assert np.isfinite(value) and "abcde"[sum(value >= edge for edge in edges)] == quiz.questions[name].key, name
    ordering = Ranking.from_values(drops, eps=.01)
    assert ordering.grade(quiz.questions["Q5"].key_text)[0] == ordering.out_of, "Q5"
    print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

Start with the two staircases. They come from identical models at shared coordinates. The coarser grid
delays the first *observed* pass. In Q2 use the log scale to compare the two orange bars. Giving the checkpoints
independent coordinates hides the wrong pairing.

In the bottom row, Q3 and Q5 plot accuracy **lost**, so a taller bar means a more damaging patch.
The middle panel instead shows the signed margin on one input. Only the bottom right cell predicts correctly.
</details>

## What this quiz tested

- Q1 separated a change in the checkpoint grid from a change in the model.
- Q2 found a dictionary that hides an alignment error.
- Q3 used tied examples to explain why an unchanged component still matters.
- Q4 measured the part of the improvement that needs both factors to move.
- Q5 showed how splitting a contribution can change what a one-column swap tells you.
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

No actual fine-tune, Pythia activations or trained crosscoder is run. The finite product task and smooth checkpoint path are constructed and exhaustively observed. Sparse codes use a supplied dictionary; neuron alignment is known by design. Native attribution, feature discovery and capability-emergence claims remain unqualified.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further Reading

- [Biderman et al.: Pythia](https://arxiv.org/abs/2304.01373) — checkpoint identities and controlled training-data order.
- [Lindsey et al.: Sparse Crosscoders for Cross-Layer Features and Model Diffing](https://transformer-circuits.pub/2024/crosscoders/index.html) — preliminary research update on learned shared features; our fixed signed coding problem is a teaching bridge.
- [Schaeffer et al.: Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) — metric choice can produce apparent emergence; it does not settle every capability claim.
'''
