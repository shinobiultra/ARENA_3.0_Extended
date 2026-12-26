# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "Same task, different computations",
        "icon": "1-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Different objectives, different denominators",
        "icon": "2-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Compare representations without confusing coordinates",
        "icon": "3-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Build a fair checkpoint comparison",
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
# [17.4] Training Dynamics Across Architectures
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
By the end of this notebook, you will have shown that representation rotation can preserve CKA, rank and task information while anisotropic scaling and example misalignment change the comparison, using a finite token-memory task and shuffled-label controls.

A sequence has six binary tokens. The downstream question is always: **what was the first token?** An autoregressive transformer, a selective state-space model, a masked-token model and a joint-embedding predictor could all represent the answer, but their training losses do not mean the same thing. If one gets to loss .1 sooner, does it learn memory faster?

Before running that expensive comparison, we need implementations and controls that cannot be fooled by units,
a changed feature basis, mismatched example order or an ever-larger probe. You will build the core causal
attention and selective recurrence calculations, the two different objective reductions, and the checkpoint
metrics. Then you will inspect fixed **constructed representation checkpoints** of the same task. Their
coordinate is a chosen signal amplitude; it is not measured training time.

A full study would call for training small AR transformer, Mamba, masked-diffusion LM and JEPA models on a common suite. That full four-architecture experiment is pending. The study edition supplies runnable metric and objective tooling without mislabeling a diagonal recurrence as native Mamba, a masked CE slice as a full diffusion ELBO, or latent MSE as a full JEPA training recipe.

Allow 100–140 minutes. All default examples are deterministic CPU arrays with no downloads.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [17.1] Grokking and Checkpoint Archaeology on Modular Addition and [11.1] PCA, SVD and Geometry Controls.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Same task, different computations

> ##### Learning Objectives
>
> - Implement causal attention and a diagonal selective state-space recurrence on the same sequence.

### 2️⃣ Different objectives, different denominators

> ##### Learning Objectives
>
> - Compute masked-token and latent-prediction losses and keep their units separate.

### 3️⃣ Compare representations without confusing coordinates

> ##### Learning Objectives
>
> - Implement centered linear CKA, singular-value effective rank and a frozen linear probe with controls.

### 4️⃣ Build a fair checkpoint comparison

> ##### Learning Objectives
>
> - Align example identities and budget axes, then distinguish analytic checkpoint geometry from native training evidence.

### 🎯 Held-out Quiz

The same six tokens can give a different memory trace, and the same answers can look different to a frozen probe.
You'll predict five changes before checking them with the functions you built.

> ##### Learning Objectives
>
> - Trace which positions contribute to a memory, a loss and a token count
> - Distinguish a change in row identity from a change in geometry
> - Compare frozen, transformed and refitted readers after a change of coordinates

### ☆ Bonus

Consider what it would take to compare learning curves from four trained architectures.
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
section = "part4_cross_architecture_dynamics"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part4_cross_architecture_dynamics.tests as tests
import part4_cross_architecture_dynamics.utils as utils
MAIN = __name__ == "__main__"
np.set_printoptions(precision=4, suppress=True)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Same task, different computations
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
For a single sequence, queries and keys have shape $[T,d_k]$ and values $[T,d_v]$. Causal attention computes $\mathrm{softmax}(QK^\top/\sqrt{d_k}+M)V$, where future entries of $M$ are $-\infty$. This gives the computation an AR model can use, but training still needs embeddings, residual blocks, normalization, readout and an optimizer.

A selective SSM instead updates a state. For a diagonal one-state-per-channel system,
$h_t=\exp(\Delta_t A)h_{t-1}+B_t u_t(\exp(\Delta_t A)-1)/A$ and $y_t=C_t h_t$. Handle $A=0$ by its limit
$\Delta_t$. Here $\Delta,B,C$ are input-dependent arrays supplied by the caller. This exact zero-order-hold
recurrence teaches discretization and selectivity. Full Mamba adds learned projections, multiple states,
convolution/gating and its hardware-aware scan; those are not secretly supplied by our helper.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `causal_attention`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return attention output [T,dv] from Q,K,V. Require matching sequence lengths; mask future positions before row normalization.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def causal_attention(q, k, v):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores=q@k.T/np.sqrt(q.shape[-1])
    scores=np.where(np.tril(np.ones(scores.shape,dtype=bool)),scores,-np.inf)
    weights=np.exp(scores-scores.max(axis=-1,keepdims=True))
    weights/=weights.sum(axis=-1,keepdims=True)
    return weights@v
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_causal_attention(causal_attention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Zero queries and keys must produce running means; a future value must never affect an earlier output.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Uniform causal attention on [1,3,8] returns [1,2,4].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `selective_scan`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return outputs [T,d] for supplied u, delta, B, C of shape [T,d] and diagonal A [d]. Start state zero; use stable expm1 and the exact A=0 limit. This is a small scalar-channel SSM, not the full Mamba block.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def selective_scan(u, delta, a, b, c):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    state=np.zeros(u.shape[1]);outputs=[]
    for t in range(len(u)):
        decay=np.exp(delta[t]*a)
        integral=np.empty_like(decay)
        nonzero=a!=0
        integral[nonzero]=np.expm1(delta[t,nonzero]*a[nonzero])/a[nonzero]
        integral[~nonzero]=delta[t,~nonzero]
        state=decay*state+integral*b[t]*u[t]
        outputs.append(c[t]*state)
    return np.array(outputs)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_selective_scan(selective_scan)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Use the discretization integral, not delta*B unless taking that separately labeled approximation.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">A=0, Δ=B=C=1 integrates [1,2,3] to [1,3,6].</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sequence=np.array([[1.],[-1.],[1.],[1.],[-1.],[-1.]])
q=np.zeros((len(sequence),1))
attention_output=causal_attention(q,q,sequence).ravel()
delta=np.ones_like(sequence); b=np.ones_like(sequence); c=np.ones_like(sequence)
scan_output=selective_scan(sequence,delta,np.array([-1.]),b,c).ravel()
selected_b=np.zeros_like(sequence);selected_b[0]=1
memory_output=selective_scan(sequence,delta,np.array([0.]),selected_b,c).ravel()
print("position token causal-mean leaky-scan selected-first-memory")
for i,row in enumerate(zip(sequence.ravel(),attention_output,scan_output,memory_output)):
    print(i,*[f"{v:+.3f}" for v in row])
fig,ax=plt.subplots(figsize=(8,3))
for vals,label in [(attention_output,"Uniform causal attention"),(scan_output,"Leaky SSM"),(memory_output,"Select first input, no decay")]:
    ax.plot(np.arange(6),vals,"o-",label=label)
ax.set(xlabel="Token position",ylabel="Scalar output",title="A chosen memory mechanism vs two baselines")
ax.legend();utils.finish_figure(fig)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sequence_memory_computations.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The selected recurrence remembers the first token because we explicitly set its input gate at position zero and chose no decay. Uniform attention averages later distractors; the leaky recurrence discounts early information. These are chosen computations, not evidence that any trained architecture succeeds or fails on the task.

</details>

## Summary of 1️⃣

Both attention and recurrence can carry sequence information. Their capacity does not by itself establish learning speed, accuracy or compute efficiency.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Different objectives, different denominators
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
AR negative log likelihood averages $-\log p(x_{t+1}\mid x_{\le t})$ over scored destinations. A masked-token objective averages negative log probability over **masked target sites**, with corruption schedule and time weighting declared separately. We implement that per-slice reduction; it is not the complete masked diffusion likelihood bound.

JEPA-style prediction compares a context prediction to target **representations**, rather than predicting
token IDs. A simple squared-error slice averages across batch, target positions and feature dimensions. Its
numerical scale depends on representation scaling and normalization. A real JEPA system needs a target encoder
and a specified stop-gradient/EMA update to prevent trivial joint collapse; computing an array loss does not
implement those safeguards.

Never put these raw losses on one shared “capability” axis. They answer different questions and use different denominators. Use a common frozen downstream task as a separate measurement.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `token_nll`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compute per-site [batch,T] negative log probability from [batch,T,vocab] logits and integer targets [batch,T], using stable log-sum-exp. Alignment is the caller’s responsibility.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def token_nll(logits, targets):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    m=logits.max(axis=-1,keepdims=True)
    log_z=m[...,0]+np.log(np.exp(logits-m).sum(axis=-1))
    chosen=np.take_along_axis(logits,targets[...,None],axis=-1)[...,0]
    return log_z-chosen
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_token_nll(token_nll)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Keep both batch and token dimensions until a later objective defines its mask and denominator.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Targets with probabilities .75 and .5 give [.287682,.693147].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `masked_token_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Average supplied per-site losses only where a boolean mask is true. Raise on an empty mask. This is one corruption-time slice, without diffusion time weighting.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def masked_token_loss(losses, mask):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not np.any(mask):
        raise ValueError("No masked targets")
    return float(np.mean(losses[mask]))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_masked_token_loss(masked_token_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Do not divide by the total number of tokens, which changes with mask rate.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Losses [1,100,3], mask [true,false,true] give 2, not 4/3.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `latent_prediction_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return mean squared error between equally shaped prediction and fixed target arrays. The target array is an already frozen snapshot; a native autograd implementation must separately detach/EMA its target encoder.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def latent_prediction_loss(prediction, target):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if prediction.shape != target.shape:
        raise ValueError("Prediction/target shape mismatch")
    return float(np.mean((prediction-target)**2))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_latent_prediction_loss(latent_prediction_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The reduction includes feature dimensions, unlike token CE.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Prediction [1,3] vs target [0,1] has MSE 2.5; both-zero collapse also has loss 0.</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

site_losses=np.array([[1.,100.,3.]])
mask=np.array([[True,False,True]])
print("masked slice loss",masked_token_loss(site_losses,mask))
print("latent loss",latent_prediction_loss(np.array([[1.,3.]]),np.array([[0.,1.]])))
print("scaled latent loss",latent_prediction_loss(np.array([[2.,6.]]),np.array([[0.,2.]])))
print("collapsed latent loss",latent_prediction_loss(np.zeros((2,3)),np.zeros((2,3))))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">masked slice loss 2.0
latent loss 2.5
scaled latent loss 10.0
collapsed latent loss 0.0</pre>

</details>

The masked loss ignores the unscored 100. Doubling both latent arrays multiplies MSE by four without changing any token prediction. Collapse produces a deceptively good zero reconstruction loss. These are reasons to keep objectives separate and measure task behavior.

## Summary of 2️⃣

You can now detect two unfair comparisons: a denominator changed by mask rate, and a latent objective rescaled by representation magnitude.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Compare representations without confusing coordinates
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Linear CKA compares centered representations of the **same examples**. For $X_c,Y_c$ centered over examples,
$$\operatorname{CKA}(X,Y)=\frac{\|X_c^\top Y_c\|_F^2}{\|X_c^\top X_c\|_F\,\|Y_c^\top Y_c\|_F}.$$
It is invariant to orthogonal feature rotations and global rescaling, but not arbitrary anisotropic scaling. If either centered representation is zero, the normalization is undefined: report NaN instead of perfect agreement.

Effective rank is $\exp(-\sum_i p_i\log p_i)$ with $p_i=\sigma_i/\sum_j\sigma_j$ for the singular values of centered activations. We use singular-value mass, **not squared singular-value energy**; those are different valid conventions and must not be silently mixed. Define zero rank for a collapsed representation. Rank measures dimensional spread, not whether that spread contains the answer.

A ridge probe can measure linearly recoverable information: fit on one frozen subset, freeze regularization, then score a separate monitored subset. A probe is a learned readout, not proof that the original model uses the feature. A shuffled TRAIN-label probe is its negative control.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `center_features`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Subtract the column mean from [examples,features]. Preserve the example dimension and input array.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def center_features(x):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return x-x.mean(axis=0,keepdims=True)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_center_features(center_features)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Center over examples (axis 0), not within each feature vector.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">[[1,2],[3,6]] centers to [[-1,-2],[1,2]].</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `linear_cka`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compute centered linear CKA, allowing different feature widths but requiring the same ordered examples. Return NaN for a zero denominator.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def linear_cka(x, y):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if len(x)!=len(y):
        raise ValueError("Need same examples")
    x=center_features(x);y=center_features(y)
    den=np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y)
    return float(np.linalg.norm(x.T@y)**2/den) if den else float("nan")
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_linear_cka(linear_cka)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The independent test uses centered Gram matrices rather than your feature-space formula.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">A translated orthogonal rotation has CKA 1; a collapsed representation gives NaN.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `effective_rank`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return the entropy effective rank of centered activations using normalized singular values. Ignore zero singular values when taking logs; return 0 for an exactly collapsed representation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def effective_rank(x):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    s=np.linalg.svd(center_features(x),compute_uv=False)
    if s.sum()==0:
        return 0.0
    p=s[s>0]/s.sum()
    return float(np.exp(-np.sum(p*np.log(p))))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_effective_rank(effective_rank)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Do not square singular values; the convention in this notebook is nuclear-mass entropy.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Two equal nonzero singular values give rank 2; one gives 1; collapse gives 0.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_ridge_probe`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Fit a centered ridge linear readout to signed targets with an unpenalized intercept. Return weights [d] and scalar bias. Require positive ridge regularization.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_ridge_probe(x, targets, ridge=.1):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if ridge<=0:
        raise ValueError("Use positive ridge")
    mean_x=x.mean(axis=0);mean_y=targets.mean()
    xc=x-mean_x;yc=targets-mean_y
    w=np.linalg.solve(xc.T@xc+ridge*np.eye(x.shape[1]),xc.T@yc)
    return w,float(mean_y-mean_x@w)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_ridge_probe(fit_ridge_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

An intercept is not a feature that should be shrunk by ridge.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">X=[4,6], labels[-1,1], ridge2 gives w=.5,b=-2.5.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `probe_accuracy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Evaluate a frozen readout on features and signed targets. A zero score is counted incorrect, using target*score >0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def probe_accuracy(x, targets, weights, bias):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return float(np.mean(targets*(x@weights+bias)>0))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_probe_accuracy(probe_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Keep the scoring tie rule fixed across architectures and checkpoints.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Two correct nonzero margins and one tie give accuracy 2/3.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
If we rotate every feature vector by the same orthogonal matrix, will CKA or effective rank change? If we permute example rows at only one checkpoint, what breaks? Will a small-amplitude answer feature reduce probe accuracy even when the feature is mathematically present? Record values or directions before inspecting the output.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sequences=np.array(list(product([-1.,1.],repeat=6)))
labels=sequences[:,0]
noise=sequences[:,1:4]
ids=["".join("1" if x>0 else "0" for x in row) for row in sequences]
rng=np.random.default_rng(17)
order=rng.permutation(len(sequences));train=order[:32];dev=order[32:]
# These are distinct finite sequences with overlapping abstract feature combinations.
# TRAIN fits probes; DEV is monitored throughout; there is no untouched TEST.
q,_=np.linalg.qr(rng.normal(size=(4,4)))
row_shuffle=rng.permutation(len(sequences))
shuffled_train_labels=rng.permutation(labels[train])
strengths=np.array([0.,.01,.05,.1,.3,1.])
representations=[np.column_stack([g*labels,noise]) for g in strengths]
rank=[];cka=[];cka_wrong=[];acc=[];acc_control=[]
for rep in representations:
    rank.append(effective_rank(rep));cka.append(linear_cka(rep,rep@q))
    cka_wrong.append(linear_cka(rep,(rep@q)[row_shuffle]))
    w,bias=fit_ridge_probe(rep[train],labels[train],ridge=.1)
    wc,bc=fit_ridge_probe(rep[train],shuffled_train_labels,ridge=.1)
    acc.append(probe_accuracy(rep[dev],labels[dev],w,bias))
    acc_control.append(probe_accuracy(rep[dev],labels[dev],wc,bc))
print("g rank CKA_rotation CKA_wrong_rows DEV_probe shuffled_TRAIN_probe")
for row in zip(strengths,rank,cka,cka_wrong,acc,acc_control):
    print(" ".join(f"{x:.4f}" for x in row))
fig,axes=plt.subplots(1,3,figsize=(14,3.5))
axes[0].plot(strengths,rank,"o-",label="Constructed signal + nuisance")
axes[0].axhline(effective_rank(noise),ls="--",color="gray",label="Nuisance-only rank")
axes[0].set(xlabel="Chosen signal amplitude",ylabel="Singular-value effective rank",title="Rank is not task information");axes[0].legend()
axes[1].plot(strengths,cka,"o-",label="Orthogonal rotation")
axes[1].plot(strengths,cka_wrong,"o-",label="Wrong example pairing")
axes[1].set(xlabel="Chosen signal amplitude",ylabel="Centered linear CKA",title="Coordinate vs identity control");axes[1].legend()
axes[2].plot(strengths,acc,"o-",label="Frozen-ridge DEV probe")
axes[2].plot(strengths,acc_control,"o-",label="Shuffled TRAIN-label probe")
axes[2].axhline(.5,ls="--",color="gray",label="Balanced chance")
axes[2].set(xlabel="Chosen signal amplitude",ylabel="Monitored DEV accuracy",title="Same task, same probe protocol");axes[2].legend()
utils.finish_figure(fig)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/checkpoint_geometry_signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The orthogonal rotation preserves CKA even though individual feature coordinates change completely. Row
misalignment destroys the intended comparison. Nuisance features already give rank three before the answer
channel appears, so high rank alone is not success. With positive ridge, finite-amplitude signal competes with
spurious finite-sample nuisance correlations; information present in principle is not the same as perfect
performance by a fixed regularized probe. DEV is intentionally viewed across the whole curve and cannot later
be called untouched TEST.

</details>

## Summary of 3️⃣

A representation comparison needs row identity, a declared rank convention and a frozen probe. These metrics measure different aspects of change; agreement is evidence to interpret, not a universal equivalence.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Build a fair checkpoint comparison
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Native architectures need comparable *task access* and *budgets*. AR sees a prefix; a bidirectional masked model may see both sides of a gap. To compare first-token memory, give every evaluated readout exactly the same available context. JEPA predicts latent targets, so fit the same downstream probe under the same training-role rules instead of comparing its raw loss with token CE.

Plot checkpoint metrics against optimizer steps **and** processed tokens, then add measured device time and a
declared compute estimate if available. A step that evaluates many corruption times or target blocks differs
from a single AR minibatch. Cumulative tokens alone do not establish matched FLOPs or walltime. The next
exercise makes that arithmetic visible without inventing hardware speed measurements.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cumulative_tokens`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Convert per-checkpoint-interval updates, global batch size and sequence length into cumulative processed tokens. Use the actual global batch after accumulation. Include repeated token processing in multiple objective passes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cumulative_tokens(updates, batch_size, sequence_length, passes=1):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if batch_size<=0 or sequence_length<=0 or passes<=0 or np.any(np.asarray(updates)<0):
        raise ValueError("Invalid budget count")
    return np.cumsum(np.asarray(updates))*batch_size*sequence_length*passes
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cumulative_tokens(cumulative_tokens)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The input counts are interval updates, not already cumulative steps.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">[2,3] updates with batch4,length8 gives [64,160] processed tokens; two passes doubles it.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `align_examples`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Reorder candidate activations into reference ID order. Reject duplicates or missing/extra IDs. This is explicit alignment, unlike blindly sorting both data arrays.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def align_examples(reference_ids, candidate_ids, candidate):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if len(set(reference_ids))!=len(reference_ids) or len(set(candidate_ids))!=len(candidate_ids):
        raise ValueError("Example IDs must be unique")
    if set(reference_ids)!=set(candidate_ids) or len(candidate_ids)!=len(candidate):
        raise ValueError("Example identity mismatch")
    positions={eid:i for i,eid in enumerate(candidate_ids)}
    return candidate[[positions[eid] for eid in reference_ids]]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_align_examples(align_examples)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Use ID→row indexing, and verify one-to-one identity before reordering.

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Candidate rows b=2,a=1 align to [1,2].</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

aligned=align_examples(ids,[ids[i] for i in row_shuffle],(representations[-1]@q)[row_shuffle])
print("aligned rotation CKA",linear_cka(representations[-1],aligned))
print("one-pass token budget",cumulative_tokens([10,10,20],8,6))
print("two-pass token budget",cumulative_tokens([10,10,20],8,6,passes=2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Reference measurement</summary>

<pre style="white-space: pre-wrap">g=0: rank3, rotated CKA1, wrong-row CKA .0742,
      monitored DEV probe .3750, shuffled TRAIN-label probe .4375
g=.05: rank3.2035, rotated CKA1, wrong-row CKA .0744,
       monitored DEV probe1, shuffled TRAIN-label probe .4375
g=1: rank4, rotated CKA1, wrong-row CKA .0996,
     monitored DEV probe1, shuffled TRAIN-label probe .4375</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Scale only the first feature of the final representation by 10. Predict CKA to the unscaled representation, effective rank and frozen-probe behavior. Then refit the same ridge protocol and compare with its shuffled-label control. This changes geometry anisotropically rather than rotating its coordinate basis.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_scale=10.
base=representations[-1]
changed=base@np.diag([play_scale,1,1,1])
# Freeze the reader in the original coordinates before fitting either reader on the scaled data.
frozen_w, frozen_bias = fit_ridge_probe(base[train], labels[train], ridge=.1)
print("frozen DEV accuracy", probe_accuracy(changed[dev], labels[dev], frozen_w, frozen_bias))
w,bias=fit_ridge_probe(changed[train],labels[train],ridge=.1)
wc,bc=fit_ridge_probe(changed[train],shuffled_train_labels,ridge=.1)
print("anisotropic CKA",linear_cka(base,changed))
print("anisotropic effective rank",effective_rank(changed))
print("refit DEV accuracy",probe_accuracy(changed[dev],labels[dev],w,bias))
print("shuffled-label refit DEV accuracy",probe_accuracy(changed[dev],labels[dev],wc,bc))
fig,ax=plt.subplots(figsize=(6,3))
for rep,label in [(base,"Equal feature scales"),(changed,"Answer channel ×10")]:
    singular=np.linalg.svd(center_features(rep),compute_uv=False)
    ax.plot(np.arange(1,5),singular/singular.sum(),"o-",label=label)
ax.set(xlabel="Singular value index",ylabel="Normalized singular-value mass",title="Same answer, different spectral geometry")
ax.legend();utils.finish_figure(fig)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/architecture_geometry_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Interpreting the result

An orthogonal basis change is a coordinate change; anisotropic scaling changes the relative variance assigned to features. CKA and effective rank respond accordingly, while a correctly refit task probe may still read the same bit. A high representation-similarity score need not imply a shared computation, and a low score need not imply a missing capability.

### The pending native comparison

Freeze a task suite including first-token recall, delayed copying and a distractor change. For each task
specify TRAIN, monitored DEV, untouched TEST, exact tokenization and permissible context. Use an actual small
AR transformer, a native Mamba implementation, a masked diffusion LM with its time-weighted objective, and a
JEPA implementation with context/target encoders and a declared target update. Freeze comparable
parameter/budget ranges and a checkpoint cadence. Do not choose architecture-specific best checkpoints on
TEST.

Save ordered representations, logits or downstream readout inputs, losses with denominators,
step/token/time/compute counters and model hashes. Reuse your visible alignment, CKA, rank and probe
functions; include row-shuffle and shuffled TRAIN-label controls at each checkpoint. Compare learning curves
over **real** budget axes, with independent seeds and a fixed onset rule. None of the constructed signal
curves in this notebook should be copied into that figure as architecture measurements.

**Anomaly hunt:** one model has lower rank and lower raw loss but better memory accuracy. Explain why neither observation is contradictory. Which objective scaling, information-access or collapsed-target control would you inspect first?

## Summary of 4️⃣

You have runnable measurement tools and explicit comparison boundaries. The next scientific step is a separately authorized native training campaign, not a relabeling of these fixtures.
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
Two researchers disagree about which model learned first-token recall faster. One counted updates and the other
counted tokens. What else can change your answer when you compare checkpoints?

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

These are five changes you haven't run yet. Start each from the original lesson settings. We'll use the same
constructed sequences, and Part 3's seed 17 for its split and controls. DEV is still the panel we watched
throughout the lesson.

Write your predictions and a sentence of reasoning for each before you try any of the changes. Name a result
that guided you. The four interval questions earn full points for the right interval and zero otherwise. The
ranking earns one point per correctly ordered pair. There are 20 points in total, scored locally.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Pause the clock &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** On `[1, -1, 1, 1, -1, -1]` the leaky scan ended at −0.755. The hand-built memory that
selected only the first input and had no decay ended at +1.

**This question changes** the time steps of the leaky scan. Let the first token run for one unit of time,
then set every remaining time step to zero. Leave $A=-1$ and the input and output gates at one.

```diff
- delta = np.ones_like(sequence)
+ delta = np.zeros_like(sequence)
+ delta[0] = 1
  selective_scan(sequence, delta, np.array([-1.]), b, c)[-1, 0]
```

**What is the final scalar output?**

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.50 | −0.50 to 0 | 0 to 0.50 | 0.50 to 0.90 | 0.90 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A second sequence &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 2 the selected losses 1 and 3 averaged to 2. The unselected 100 made no difference.

**This question changes** the batch. The second sequence has only one selected token. Give the whole batch to
the same function in a single call.

```diff
- site_losses = np.array([[1., 100., 3.]])
- mask = np.array([[True, False, True]])
+ site_losses = np.array([[1., 100., 3.], [9., 100., 100.]])
+ mask = np.array([[True, False, True], [True, False, False]])
  masked_token_loss(site_losses, mask)
```

**What loss does the function return?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 4 | 4 to 5 | 5 to 6 | 6 to 9 | 9 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. The earlier checkpoint &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 5 points

**From the lesson.** Part 4 counted 1,920 processed tokens for 40 updates with a batch of eight six-token
sequences and one pass per update.

**This question changes** how soon a second run reaches the same memory score and how many times it processes
each sequence. Suppose run A reaches it after the original 40 updates. Run B reaches it after just 24 updates
but processes the batch twice at every update. The lists below count updates **between** checkpoints.

```diff
  tokens_A = cumulative_tokens([10, 10, 20], 8, 6)[-1]
- tokens_B = cumulative_tokens([10, 10, 20], 8, 6, passes=2)[-1]
+ tokens_B = cumulative_tokens([8, 8, 8], 8, 6, passes=2)[-1]
```

**What is the ratio `tokens_B / tokens_A` at those two checkpoints?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.75 | 0.75 to 1 | 1 to 1.5 | 1.5 to 2 | 2 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Pair every sequence with its opposite first bit &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** At $g=1$, the representation has four columns containing the first four signs. A rotation
gave CKA 1, but shuffling the rows on just one side gave 0.0996.

**This question changes** the shuffle. Keep the rotation. Pair each row on the left with the row on the
right whose **first** bit is flipped and whose five other bits are identical. In the order produced by
`product` this swaps the two halves of the table.

```diff
  rep = representations[-1]
- linear_cka(rep, (rep @ q)[row_shuffle])
+ opposite = np.r_[32:64, 0:32]
+ linear_cka(rep, (rep @ q)[opposite])
```

**What CKA do you get before correcting the IDs?** The calculation uses all 64 sequences.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.45 | 0.45 to 0.70 | 0.70 to 0.95 | 0.95 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Shrink and reverse the answer channel &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Multiplying the answer channel by ten kept DEV accuracy at 1 for the frozen reader and
the refit. At the weak positive signal $g=0.01$, a fresh ridge probe scored 0.375.

**This question changes** the scale in Part 4 to **−0.01**. Use the same 32 TRAIN and 32 monitored DEV
sequences. Fit the original reader at $g=1$, with the lesson's ridge penalty of 0.1.

```diff
- play_scale = 10.
+ play_scale = -.01
  changed = base @ np.diag([play_scale, 1, 1, 1])
```

Compare three readers on `changed[dev]`.

- **A · Frozen.** Keep the original weights and bias.
- **B · Transformed.** Divide only the original first weight by `play_scale`. Keep the bias.
- **C · Refitted.** Fit a new probe on `changed[train]` using the original TRAIN labels and penalty.

**Rank their DEV accuracies from lowest to highest.** Use `<` between different accuracies and `=` for
accuracies within 0.01 of each other.

## Your answers

Use `a` to `e` for Q1–Q4 and a ranking for Q5. Explain each prediction using one result from this lesson.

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
        "Q2": Interval("b", points=4),
        "Q3": Interval("c", points=5),
        "Q4": Interval("e", points=5),
        "Q5": Ranking("A < C < B"),
    })
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

The first three calculations are deterministic. Q4 uses the rotation and random control from seed 17.
Q5 uses that same seed's TRAIN and DEV split.

<details>
<summary>Reveal Q1 · Pause the clock</summary>

**Answer d.** The final output is **0.632121**, the value after the very first input.

**The mental model.** At the first position you still have Part 1's leaky scan. The input coefficient
is $(e^{-1}-1)/(-1)=1-e^{-1}$. On every later step the state multiplier is $e^0=1$ and the new input
coefficient is zero. The first state survives unchanged.

If you chose e, you remembered that the selected memory ended at 1. In that run $A=0$ even on the first write.
Here only the later clock ticks disappear.
</details>

<details>
<summary>Reveal Q2 · A second sequence</summary>

**Answer b.** The three selected losses give $(1+3+9)/3=$ **4.333333**.

**The mental model.** Part 2's mask picks out individual tokens. The first row contributes two of them and
the second row contributes one. Try comparing this batch with a model that scores 5 on every selected token.
Our model wins if every selected token gets one vote.

If you chose c, you probably averaged the two row means, $(2+9)/2=5.5$. With one vote per sequence, the other
model wins. Decide which question you mean before you pick a denominator.
</details>

<details>
<summary>Reveal Q3 · The earlier checkpoint</summary>

**Answer c.** B processes **2,304** tokens against A's **1,920**, a ratio of **1.20**.

**The mental model.** Part 4's second pass counts the same batch again. The ratio of update counts is
$24/40=0.6$. Multiply by two passes to see why B needs 20% more token processing to reach the same score.

If you chose a, you counted optimizer updates correctly. That answers a different question. Even the corrected
token counts leave wall time open, because attention and a recurrence can do different work per token.
</details>

<details>
<summary>Reveal Q4 · Pair every sequence with its opposite first bit</summary>

**Answer e.** CKA is **1.0000**, even though **0 of 64** IDs match. Correcting the IDs also gives 1.0000.

**The mental model.** Flipping the first bit everywhere multiplies the first feature by −1. That's an
orthogonal reflection. Composing it with Part 3's rotation still preserves every inner product between rows.
The correct memory label changes on every pair, yet the geometry looks perfect.

If you chose a, you remembered the random shuffle's 0.0996. This permutation has structure. Use the actual
sequence IDs to check correspondence, even when the similarity score looks reassuring.
</details>

<details>
<summary>Reveal Q5 · Shrink and reverse the answer channel</summary>

**Answer `A < C < B`.** The frozen reader gets **0/32**, the refit **12/32** and the transformed reader **32/32**
on the monitored DEV examples.

**The mental model.** A keeps a positive first weight but the answer sign is now reversed. Every DEV margin
turns negative. B undoes the change exactly, since $(s x_0)(w_0/s)=x_0w_0$. C faces the same trade-off you saw at $g=0.01$
in Part 3. Changing the sign of a column can flip the fitted weight without changing its ridge penalty. Undoing
the shrinkage requires a much larger weight, which the penalty discourages.

If you chose `B = C`, you treated a refit as a change of coordinates. B preserves every logit by construction.
C solves a new regularised optimisation problem. Even the shuffled-label refit gets 14/32 here. Two more
correct answers on this small, repeatedly inspected panel give us little reason to favour that control.
</details>

## Try it yourself - reproduce one result

Start with Q4. Then change `flip_bit` from 0 to 4, counting from zero. The fifth bit never enters the
representation. Which check can still tell that every sequence is paired incorrectly?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

flip_bit = 0  # choose 0 through 5
play_order = np.arange(len(ids)) ^ (1 << (5 - flip_bit))
play_rep = representations[-1]
print("Matching IDs:", sum(ids[i] == ids[j] for i, j in enumerate(play_order)))
print("Matching labels:", int((labels == labels[play_order]).sum()))
print("CKA:", round(linear_cka(play_rep, (play_rep @ q)[play_order]), 4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

Run the five changes with your own functions. The last lines compare the resulting intervals and ranking
with the written key. The optional experiments above can use any scale or bit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    # Q1. Keep the same leaky dynamics, but pause after the first token.
    paused = np.zeros_like(sequence)
    paused[0] = 1
    paused_trace = selective_scan(sequence, paused, np.array([-1.]), b, c).ravel()
    q1 = paused_trace[-1]
    print(f"Q1  Final state with paused clock {q1:.6f}, ordinary leaky scan {scan_output[-1]:.6f}")

    # Q2. Pool selected tokens or give each row the same weight.
    batch_losses = np.array([[1., 100., 3.], [9., 100., 100.]])
    batch_mask = np.array([[True, False, True], [True, False, False]])
    q2 = masked_token_loss(batch_losses, batch_mask)
    row_average = np.mean([masked_token_loss(row, keep) for row, keep in zip(batch_losses, batch_mask)])
    constant_loss = masked_token_loss(np.full_like(batch_losses, 5.), batch_mask)
    print(f"Q2  Per token {q2:.6f}, per sequence {row_average:.2f}, constant comparison {constant_loss:.2f}")

    # Q3. The checkpoint intervals sum to 40 and 24 updates.
    tokens_a = cumulative_tokens([10, 10, 20], 8, 6)[-1]
    tokens_b = cumulative_tokens([8, 8, 8], 8, 6, passes=2)[-1]
    q3 = tokens_b / tokens_a
    print(f"Q3  Processed tokens A {tokens_a}, B {tokens_b}, ratio B/A {q3:.2f}")

    # Q4. Compare a structured row permutation with the random permutation from Part 3.
    rep = representations[-1]
    opposite = np.r_[32:64, 0:32]
    opposite_ids = [ids[i] for i in opposite]
    opposite_rep = (rep @ q)[opposite]
    matching_ids = sum(s == t for s, t in zip(ids, opposite_ids))
    q4 = linear_cka(rep, opposite_rep)
    random_cka = linear_cka(rep, (rep @ q)[row_shuffle])
    repaired_cka = linear_cka(rep, align_examples(ids, opposite_ids, opposite_rep))
    print(f"Q4  {matching_ids}/64 IDs match. CKA random {random_cka:.4f}, flipped {q4:.4f}, repaired {repaired_cka:.4f}")

    # Q5. All readers use the same split (seed 17). The transformation changes no labels.
    scales = np.array([-.01, 1., 1., 1.])
    scaled = rep * scales
    original_w, original_bias = fit_ridge_probe(rep[train], labels[train], ridge=.1)
    readers = {
        "A": (original_w, original_bias),
        "B": (original_w / scales, original_bias),
        "C": fit_ridge_probe(scaled[train], labels[train], ridge=.1),
    }
    np.testing.assert_allclose(scaled @ readers["B"][0] + readers["B"][1], rep @ original_w + original_bias)
    scores = {name: probe_accuracy(scaled[dev], labels[dev], *reader) for name, reader in readers.items()}
    control = fit_ridge_probe(scaled[train], shuffled_train_labels, ridge=.1)
    shuffled_score = probe_accuracy(scaled[dev], labels[dev], *control)
    for name, score in scores.items():
        print(f"Q5  Reader {name}, {round(len(dev) * score)}/{len(dev)} on monitored DEV")
    print(f"    Shuffled TRAIN labels, {round(len(dev) * shuffled_score)}/{len(dev)} on monitored DEV")

    blue, amber, grey = "#18629b", "#bb5019", "#64748b"
    fig, panels = plt.subplot_mosaic([["clock", "clock", "loss"], ["tokens", "rows", "readers"]],
                                    figsize=(13, 7), layout="constrained")
    ax = panels["clock"]
    ax.plot(scan_output, "o-", color=blue, label="Ordinary leaky scan")
    ax.plot(paused_trace, "s--", color=amber, label="Clock paused after first token")
    ax.plot(memory_output, ":", color=grey, lw=2, label="Selected input, no decay")
    ax.set(title="Q1 · What survives the distractors?", xlabel="Token position", ylabel="Scalar output", ylim=(-1, 1.15))
    ax.legend(loc="lower left", fontsize=9)

    ax = panels["loss"]
    bars = ax.bar(["Selected tokens", "Sequences"], [q2, row_average], color=[blue, amber])
    ax.axhline(constant_loss, color=grey, ls="--", label="Constant loss")
    ax.bar_label(bars, fmt="%.2f")
    ax.set(title="Q2 · Same losses, different weights", xlabel="Units given equal weight", ylabel="Mean loss", ylim=(0, 7))
    ax.legend(loc="upper left", fontsize=9)

    ax = panels["tokens"]
    bars = ax.bar(["A · 40", "B · 24"], [tokens_a, tokens_b], color=[blue, amber])
    ax.bar_label(bars, fmt="%d")
    ax.set(title="Q3 · Count each pass", xlabel="Run and update count", ylabel="Processed tokens", ylim=(0, 2750))

    ax = panels["rows"]
    bars = ax.bar(["Random", "First bit", "Repaired"], [random_cka, q4, repaired_cka], color=[grey, amber, blue])
    ax.bar_label(bars, fmt="%.3f")
    ax.set(title="Q4 · Check the IDs", xlabel="Row pairing", ylabel="Linear CKA", ylim=(0, 1.2))

    ax = panels["readers"]
    bars = ax.bar(["A\nFrozen", "B\nTransformed", "C\nRefitted"], list(scores.values()), color=blue)
    ax.axhline(shuffled_score, color=grey, ls="--", label="Shuffled-label refit")
    for bar, value in zip(bars, scores.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, max(.055, value - .08), f"{value:.3f}",
                ha="center", va="center", color="white" if value > .12 else "black")
    ax.set(title="Q5 · One scale, three readers", xlabel="Reader", ylabel="Monitored DEV accuracy", ylim=(0, 1.3))
    ax.legend(loc="upper left", fontsize=9)
    plt.show()

    for name, value, edges in [
        ("Q1", q1, [-.50, 0, .50, .90]),
        ("Q2", q2, [4, 5, 6, 9]),
        ("Q3", q3, [.75, 1, 1.5, 2]),
        ("Q4", q4, [.15, .45, .70, .95]),
    ]:
        assert np.isfinite(value) and "abcde"[sum(value >= edge for edge in edges)] == quiz.questions[name].key, name
    ordering = Ranking.from_values(scores, eps=.01)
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

The paused scan follows the blue trace for one token, then holds that value. In Q2 the dashed line is the
comparison model with a loss of five on every selected token. The winner changes when you change the averaging
unit. In Q3 the earlier checkpoint takes more processed tokens.

Compare the last two panels. A high CKA can hide a mismatched first bit. Meanwhile a reversible change of
coordinates can leave one reader completely wrong. The transformed reader recovers the original logits without
seeing another label. The dashed line marks the refit after shuffling the TRAIN labels.
</details>

## What this quiz tested

- Q1 traced both memory decay and input strength back to the same time step.
- Q2 and Q3 asked which tokens get counted and how often.
- Q4 checked whether similar geometry guarantees that rows correspond.
- Q5 separated what a representation contains from what a particular reader can recover.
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

The recurrence is a diagonal single-state teaching kernel, causal attention is one head without a complete
transformer, masked CE is one unweighted time slice, and latent MSE omits target-encoder training. Constructed
signal checkpoints are not architecture results. Probe TRAIN and monitored DEV have distinct finite sequences
but deliberately overlapping abstract feature combinations; no independent generalization or untouched TEST is
claimed. The native four-model training comparison, speed claims and scientific acceptance remain pending.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further Reading

- [Kornblith et al.: Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414) — CKA and its invariance properties.
- [Gu and Dao: Mamba](https://arxiv.org/abs/2312.00752) — input-dependent selective state spaces and efficient implementation.
- [Sahoo et al.: Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) — time-weighted masked diffusion objectives and sampling.
- [Assran et al.: I-JEPA](https://arxiv.org/abs/2301.08243) — context-to-target representation prediction; an image model, not a pretrained text JEPA supplied here.
'''
