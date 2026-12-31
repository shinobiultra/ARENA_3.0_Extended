# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "The Concept Bottleneck", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Predictive vs Reconstructive", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "PCDs on GPT-2", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Causal Faithfulness", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [7.5] Predictive Concept Decoders
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-1.png" width="350">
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
Here are two one-sentence stories, and what GPT-2 Small expects to come next after three different continuations:

| story | `" After that,"` | `" That made"` | `" Everyone was so"` |
|---|---|---|---|
| *Yesterday, the queen heard the sad news at the hospital.* | `' she'` (0.40), `' the'` (0.15) | `' her'` (0.61), `' it'` (0.09) | `' upset'` (0.13), `' sad'` (0.11) |
| *Yesterday, the kings heard the great news at the hospital.* | `' the'` (0.26), `' they'` (0.24) | `' them'` (0.23), `' the'` (0.12) | `' excited'` (0.20), `' happy'` (0.15) |

GPT-2 knows that the queen is a `she`. At layer 10, the activation at the final `"."` is full of such facts about the story. In this lesson you'll train a small network that reads *only this one activation*, squeezes it
into at most three concepts, and predicts all of GPT-2's answers from them.

Then you'll put it to the test. You'll reach into GPT-2, take the `she` concept out, and look at what GPT-2 says. What will happen?

- GPT-2 stops saying `she`, just as much as our network predicts. Then it looks as if the network has understood something about GPT-2.
- GPT-2 hardly changes. Then the network reads something that GPT-2 doesn't use.
- GPT-2 changes, but by a different amount. Then the network knows only a part of the story.

So this lesson is about **short, readable summaries** of a hidden state, like *{singular female subject, bad news}*. What would make such a summary *good*? Three things, at least:

1. **It should be sufficient.** The summary alone should be enough to predict what the model will do next, after all three continuations.
2. **Its concepts should mean what we think they mean.** If we label a concept "singular female subject", how well does it separate those stories from the rest?
3. **It should be causally right.** If the summary predicts that an edit makes `she` less likely, does the same edit in GPT-2 do that, and by the predicted amount?

**Predictive Concept Decoders** (PCDs;
[Huang, Choi, Johnson, Schwettmann & Steinhardt, 2025](https://arxiv.org/abs/2512.15712)) are built to produce
summaries that aim for property 1. An **encoder** compresses an activation into a sparse code with at most $k$ out of $m$ concepts active. Given a question, a **decoder** predicts the model's answer using only this code as information about the story.

The architecture enforces that restriction. We still have to measure how much the code lets us predict, whether the concepts match our labels and whether edits have the predicted effects.

**In this section you will:**

- train a sparse code to predict model behaviour,
- compare it with a sparse autoencoder (SAE) in a world where we know which features can affect the answers,
- train both on GPT-2 activations and test what their codes tell us about each story,
- take a concept out of GPT-2, compare the change with the PCD's prediction, and find out where in the text the change comes from.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.2] Intro to Mech Interp (hooks) and [6.1] SAE Variants (TopK).

[1.3.1] Linear Probes helps with the probing controls in section 2️⃣. [7.3] Mini Activation Oracles is related: it also
trains a decoder to answer questions about activations, but without a bottleneck you can inspect.

**Setup:** the whole notebook runs in 5 to 8 minutes on a laptop GPU, and needs about 3 GB of its memory. Downloads GPT-2 Small (about 0.5 GB).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The Concept Bottleneck

You'll build the three pieces of a PCD (a TopK concept encoder, concept embeddings that turn the sparse code into a "soft token", and a question-conditioned decoder) and train it
with a KL objective to predict the behaviour of a planted "model" whose hidden states are built from known concept directions. You'll check which ground-truth directions the
learned concepts align with.

> ##### Learning Objectives
>
> - Understand the PCD architecture: a question-agnostic sparse encoder, and a decoder that answers questions from the concepts alone
> - Implement a TopK bottleneck and a KL-to-behaviour training objective
> - Train a PCD on a planted world with known ground truth, and compare it against an untrained encoder and a marginal-distribution baseline

### 2️⃣ Predictive vs Reconstructive Bottlenecks

What if we ask the same kind of encoder to help reconstruct the activation? You'll compare the two codes on a toy where some high-variance features have no effect on behaviour. Random encoders, shuffled pairs and shuffled labels will help you judge what the models learned.

> ##### Learning Objectives
>
> - Implement a TopK SAE baseline and compare which subspace each bottleneck spends its $k$ slots on
> - Implement concept-accuracy metrics: best single-latent AUROC and held-out linear readout accuracy
> - Use random-encoder, shuffled-activation and shuffled-label controls to calibrate those metrics

### 3️⃣ PCDs on GPT-2

You'll train a PCD on GPT-2 Small's residual stream at the end of templated stories, with five "questions" (continuations whose next token GPT-2 must predict). You'll inspect the
learned concepts with a latent dashboard and test which labels you can recover on stories built from held-out subject terms, event phrases and place phrases.

> ##### Learning Objectives
>
> - Extract activations and behaviour targets (next-token distributions under several continuations) from a real model
> - Train and audit a PCD on real activations, comparing against an SAE, a no-bottleneck decoder and shuffled controls
> - Compare the labels you can read from a single latent with those you can read from the whole code

### 4️⃣ Causal Faithfulness

A decoder can predict behaviour without knowing its cause. You'll remove a concept from the activations, and compare what the PCD predicts with what the model does: first in the planted world, then in GPT-2. Then you'll take
the edit apart, place by place, with random vectors as a control, and swap activations between two stories.

> ##### Learning Objectives
>
> - Define causal faithfulness as agreement between predicted and actual changes under an edit, and measure it
> - Design a fair control for an edit
> - Explain what a decoder that was trained by watching can and can't know about edits
> - Compare where a fact can be *read* with where the model *uses* it

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: fewer slots, louder distractors, a PCD that reads another token, half an edit, and a `she` edit on stories without a `she`.

### ☆ Bonus

Dead concepts and the paper's auxiliary loss, adding questions that make new concepts appear, multi-position encoders, LLM decoders, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
'''

# ! CELL TYPE: code
# ! FILTERS: [~]
# ! TAGS: []

from IPython import get_ipython

ipython = get_ipython()
ipython.run_line_magic("load_ext", "autoreload")
ipython.run_line_magic("autoreload", "2")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Bool, Float, Int
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import HookedTransformer

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter7_activation_to_language"
section = "part5_predictive_concept_decoders"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_predictive_concept_decoders.tests as tests
import part5_predictive_concept_decoders.utils as utils

pd.set_option("display.width", 200, "display.max_columns", 20)  # wide tables on one line

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The Concept Bottleneck
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What is a Predictive Concept Decoder?

A PCD has two halves, and the important design decision is what each half is allowed to see.

**The encoder** reads an activation $a \in \mathbb{R}^{d}$ from the subject model and writes a sparse vector of concept activations $z \in \mathbb{R}^{m}$:

$$
z = \text{TopK}_k\Big(\text{ReLU}\big(W_{enc}^\top (a - b_{pre}) + b_{enc}\big)\Big)
$$

where $\text{TopK}_k$ keeps the $k$ largest entries and zeroes the rest. Each of the $m$ coordinates is a "concept", and at most $k \ll m$ of them can be on at once. **The encoder
never sees the question.** It has to commit to one summary of the activation that will be used to answer *every* question.

**The decoder** answers a question $q$ using only the concepts. In the paper, each active concept is re-embedded with a learned matrix $W_{emb}$, the result is fed to an LLM (the
decoder) as a "soft token", and the LLM reads the soft token plus a natural-language question and generates an answer. Ours is a miniature of this: we compute the soft token $s =
W_{emb}^\top z$, add a learned embedding $e_q$ for the question, and pass the sum through a small MLP that outputs a distribution over answers:

$$
s = W_{emb}^\top z, \qquad p_{\text{PCD}}(\,\cdot \mid a, q) = \text{softmax}\big(\text{MLP}(s + e_q)\big)
$$

**The objective is predictive.** The decoder's answers are trained to match *what the subject model actually does*. In the paper, the PCD is pretrained to predict the next 16
tokens of web text from the encoded activations of the 16 tokens before them, and then the decoder (but not the encoder) is finetuned on question-answer pairs. In our miniature,
each "question" is a continuation of the input text (like `" After that,"`), the "answer" is the subject model's next-token distribution after that continuation, and we minimise

$$
\mathcal{L}_{\text{PCD}} = \mathbb{E}_{a}\, \frac{1}{Q}\sum_{q=1}^{Q} D_{KL}\Big(p_{\text{model}}(\cdot \mid a, q) \,\Big\|\, p_{\text{PCD}}(\cdot \mid a, q)\Big).
$$

Nothing in this objective mentions concepts, labels, or reconstruction. The bet is that sparsity plus prediction will produce concepts we can read.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Exactly what's the same as the paper, and what's different?</summary>

| | Huang et al. (2025) | This section |
|---|---|---|
| subject model | Llama-3.1-8B-Instruct, layer 15 | a planted linear "model" (parts 1-2), GPT-2 Small layer 10 (parts 3-4) |
| encoder | linear + TopK, $m = 32{,}768$, $k = 16$, applied separately to each of 16 positions | linear + ReLU + TopK, $m = 12$, $k = 3$ or $4$, applied to one position |
| decoder | the same LLM with a LoRA adapter, reading one soft token per position plus a question | a 2-layer MLP reading one soft token plus a learned question embedding |
| training target | corpus text (the true next 16 tokens of FineWeb passages), then QA finetuning | the subject model's own next-token distribution under each question |
| concept evaluation | auto-interp scores, linear recall of user attributes | AUROC and held-out linear readout against labelled concepts |
| causal tests | none reported | concept removal in section 4️⃣ |

The biggest conceptual difference is the target. The paper predicts *text*, which in practice is close to predicting what the model would say (a well-trained model's distribution
is close to the text distribution). We predict the model's own distribution directly, which is cleaner for interpretability (we're explaining the model, not the data) and is also
what makes the causal test in section 4️⃣ well-defined: we can compare the decoder's prediction with the model's actual output under an intervention.

The paper's encoder is $\text{TopK}(W_{enc} a + b_{enc})$ without an explicit ReLU; we apply ReLU after TopK (as in Gao et al.'s TopK SAEs) so that "active" simply means
"positive".
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A planted world

Before we touch a real model, we'll build a world where we know the right answer. Our planted "subject model" has a 48-dimensional hidden state built from two kinds of ingredients:

- **6 quiet concepts** $c_0, \dots, c_5$. Each is a binary variable (on with probability 0.25) that adds a unit-norm direction $u_i$ to the hidden state. These are the things the model "knows" about its input, and they **determine its behaviour**.
- **8 loud features** $\text{loud}_0, \dots, \text{loud}_7$. Each is on with probability 0.5, with a random magnitude between 2 and 4, along its own direction $v_j$. Think of these as high-variance directions that real residual streams are full of (positional information, token identity, formatting) which happen to be irrelevant to the behaviour we care about. They **never affect behaviour**.

All 14 directions are orthonormal, and there's a little isotropic noise on top:

$$
a = \sum_{i=0}^{5} c_i\, u_i \;+\; \sum_{j=0}^{7} \text{loud}_j\, v_j \;+\; \epsilon
$$

The planted model's behaviour is a set of $Q = 4$ "questions", each with 8 possible answers. For question $q$, the answer logits are a fixed linear function of the activation's
projection onto the concept directions:

$$
p_{\text{model}}(\cdot \mid a, q) = \text{softmax}\big(W^{(q)}\, U a + b^{(q)}\big), \qquad U = [u_0, \dots, u_5]^\top
$$

and each question only depends on a couple of concepts (question 0 on $c_0, c_1$; question 1 on $c_2, c_3$; question 2 on $c_4, c_5$; question 3 on $c_0, c_3, c_5$). So every
concept matters for at least one question, and no loud feature matters for any.

We've deliberately separated variance from behavioural relevance. A code has limited room. Will it represent the high-variance features, the ones that change the answer, or a mixture?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

D_MODEL = 48
N_CONCEPTS = 6  # quiet concepts: they determine behaviour
N_LOUD = 8  # loud features: high variance, no effect on behaviour
N_QUESTIONS = 4
N_ANSWERS = 8
QUESTION_DEPENDS_ON = [[0, 1], [2, 3], [4, 5], [0, 3, 5]]
TRUE_LABELS = [f"c{i}" for i in range(N_CONCEPTS)] + [f"loud{j}" for j in range(N_LOUD)]


@dataclass
class PlantedWorld:
    concept_dirs: Float[Tensor, "n_concepts d_model"]
    loud_dirs: Float[Tensor, "n_loud d_model"]
    W_behaviour: Float[Tensor, "n_questions n_answers n_concepts"]
    b_behaviour: Float[Tensor, "n_questions n_answers"]


def make_planted_world(seed: int = 0) -> PlantedWorld:
    """Random orthonormal concept/loud directions, and a random sparse linear behaviour readout."""
    generator = t.Generator().manual_seed(seed)
    basis, _ = t.linalg.qr(t.randn(D_MODEL, D_MODEL, generator=generator))
    directions = basis[:, : N_CONCEPTS + N_LOUD].T.contiguous()
    W_behaviour = t.zeros(N_QUESTIONS, N_ANSWERS, N_CONCEPTS)
    for q, concepts in enumerate(QUESTION_DEPENDS_ON):
        W_behaviour[q][:, concepts] = 3.0 * t.randn(N_ANSWERS, len(concepts), generator=generator)
    b_behaviour = t.randn(N_QUESTIONS, N_ANSWERS, generator=generator)
    return PlantedWorld(directions[:N_CONCEPTS], directions[N_CONCEPTS:], W_behaviour, b_behaviour)


def sample_planted(
    world: PlantedWorld,
    n: int,
    seed: int,
    p_concept: float = 0.25,
    p_loud: float = 0.5,
    loud_scale: tuple[float, float] = (2.0, 4.0),
    noise: float = 0.05,
) -> tuple[Float[Tensor, "n d_model"], Float[Tensor, "n n_concepts"], Float[Tensor, "n n_loud"]]:
    """Returns (activations, binary concept labels, loud feature magnitudes)."""
    generator = t.Generator().manual_seed(seed)
    concepts = (t.rand(n, N_CONCEPTS, generator=generator) < p_concept).float()
    lo, hi = loud_scale
    loud_on = (t.rand(n, N_LOUD, generator=generator) < p_loud).float()
    loud = loud_on * (lo + (hi - lo) * t.rand(n, N_LOUD, generator=generator))
    acts = concepts @ world.concept_dirs + loud @ world.loud_dirs + noise * t.randn(n, D_MODEL, generator=generator)
    return acts, concepts, loud


def kl(p_log: Tensor, q_log: Tensor) -> float:
    """Mean KL(p || q) between log-prob tensors, summed over the last dimension and averaged over the rest."""
    return (p_log.exp() * (p_log - q_log)).sum(-1).mean().item()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the planted model's behaviour

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `planted_behaviour`, which takes a batch of activations of shape `(batch, d_model)` and returns the planted model's answer **log-probabilities** for every question, shape
`(batch, n_questions, n_answers)`, using the formula above. Remember to move the world's tensors to the activations' device.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def planted_behaviour(
    world: PlantedWorld, acts: Float[Tensor, "batch d_model"]
) -> Float[Tensor, "batch n_questions n_answers"]:
    """The planted model's answer log-probs for every question: log_softmax(W[q] @ (U a) + b[q])."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    concept_proj = acts @ world.concept_dirs.to(acts.device).T  # (batch, n_concepts)
    logits = t.einsum("qvc,bc->bqv", world.W_behaviour.to(acts.device), concept_proj)
    return (logits + world.b_behaviour.to(acts.device)).log_softmax(dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_planted_behaviour(planted_behaviour, make_planted_world)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

First project the activations onto the concept directions (`acts @ world.concept_dirs.T`, shape `(batch, n_concepts)`), then contract with `W_behaviour` over the concept dimension:
`t.einsum("qvc,bc->bqv", W, proj)`. Add the bias and apply `log_softmax` over the last dimension.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now let's build the world and sample a training set and a held-out test set. The cell also checks the two claims we made about the world: the loud features dominate the
activation's variance, and deleting them changes nothing about the behaviour, whereas deleting the concepts changes it a lot.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

world = make_planted_world(seed=0)
train_acts, train_concepts, train_loud = sample_planted(world, 20_000, seed=1)
test_acts, test_concepts, test_loud = sample_planted(world, 4_000, seed=2)
train_behaviour = planted_behaviour(world, train_acts)
test_behaviour = planted_behaviour(world, test_acts)

total_var = (train_acts - train_acts.mean(0)).pow(2).sum(-1).mean()
concept_var = (train_concepts @ world.concept_dirs).var(0).sum()
loud_var = (train_loud @ world.loud_dirs).var(0).sum()
print(f"Share of activation variance from the 6 quiet concepts: {concept_var / total_var:.1%}")
print(f"Share of activation variance from the 8 loud features: {loud_var / total_var:.1%}\n")


no_loud = planted_behaviour(world, train_acts - train_loud @ world.loud_dirs)
no_concepts = planted_behaviour(world, train_acts - train_concepts @ world.concept_dirs)
print(f"KL(behaviour || behaviour with loud features deleted): {kl(train_behaviour, no_loud):.4f} nats")
print(f"KL(behaviour || behaviour with concepts deleted):      {kl(train_behaviour, no_concepts):.4f} nats")

train_acts, test_acts = train_acts.to(device), test_acts.to(device)
train_behaviour, test_behaviour = train_behaviour.to(device), test_behaviour.to(device)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Share of activation variance from the 6 quiet concepts: 5.4%
Share of activation variance from the 8 loud features: 94.0%

KL(behaviour || behaviour with loud features deleted): 0.0000 nats
KL(behaviour || behaviour with concepts deleted):      0.6777 nats</pre>

</details>

So 94% of the variance in the hidden state is in directions the behaviour completely ignores (the KL is exactly zero because the loud directions are orthogonal to the concept
directions), and only 5.4% is in the directions that matter.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The encoder: a sparse concept bottleneck

The encoder is a TopK sparse code, the same nonlinearity as a TopK SAE (Gao et al.,
[*Scaling and evaluating sparse autoencoders*](https://arxiv.org/abs/2406.04093), 2024). Given pre-activations
$h = W_{enc}^\top(a - b_{pre}) + b_{enc} \in \mathbb{R}^m$, it keeps the $k$ largest entries of each row, sets
everything else to zero, and applies a ReLU so that a kept entry can still be "off" if it's negative:

$$
\text{TopK}_k(h)_i = \begin{cases} \max(h_i, 0) & \text{if } h_i \text{ is one of the } k \text{ largest entries of } h \\ 0 & \text{otherwise.}\end{cases}
$$

TopK makes the sparsity level a hard constraint rather than a penalty: there's no L1 coefficient to tune, and the bottleneck can never pass more than $k$ numbers' worth of
information. (It's *not* exactly $k$ numbers' worth of information, since *which* $k$ latents are active also carries information. We'll come back to that.) Gradients flow through
the kept entries only, just like a ReLU.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `topk_relu`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `topk_relu`, which takes pre-activations of shape `(..., m)` and returns a tensor of the same shape where, in each row, only the `k` largest entries are kept (and passed
through a ReLU), and every other entry is zero.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def topk_relu(pre: Float[Tensor, "... m"], k: int) -> Float[Tensor, "... m"]:
    """Keeps the k largest entries of each row (then applies ReLU to them); zeroes everything else."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_topk_relu(topk_relu)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`pre.topk(k, dim=-1)` returns the values and indices of the `k` largest entries. Make a tensor of zeros with `t.zeros_like(pre)` and use `.scatter(-1, indices, F.relu(values))` to
put the kept values back in place. `scatter` is differentiable with respect to the values you scatter, so gradients flow through the kept entries.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The decoder: answering questions from concepts alone

The decoder sees the concepts through a learned **concept embedding** $W_{emb} \in \mathbb{R}^{m \times d_{hidden}}$: each concept $i$ gets an embedding vector $W_{emb}[i]$, and
the soft token is the activation-weighted sum of the embeddings of the active concepts, $s = \sum_i z_i W_{emb}[i]$. You can think of $W_{emb}$ as the decoder's vocabulary of
concepts, and of $s$ as a single "word" made of at most $k$ concepts.

The question enters only on the decoder side, as a learned embedding $e_q$ that's added to the soft token before the MLP. For a batch, it's convenient to answer *every* question at
once: the decoder output has shape `(batch, n_questions, n_answers)`, matching `planted_behaviour`.

Here's the shape bookkeeping for one forward pass:

| tensor | shape |
|---|---|
| `acts` | `(batch, d_model)` |
| `z = encode(acts)` | `(batch, n_latents)`, at most `k` nonzeros per row |
| soft token `z @ W_emb` | `(batch, d_hidden)` |
| plus question embeddings | `(batch, n_questions, d_hidden)` (broadcast `(batch, 1, d_hidden) + (1, n_questions, d_hidden)`) |
| `mlp(...)` = answer logits | `(batch, n_questions, n_answers)` |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the `PCD` module

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

The parameters are defined for you. Implement:

- `encode(acts)`: the TopK concept code $z = \text{TopK}_k(\text{ReLU}(W_{enc}^\top(a - b_{pre}) + b_{enc}))$. Note that `W_enc` has shape `(d_model, n_latents)`, so the pre-activations are `(acts - b_pre) @ W_enc + b_enc`.
- `decode(z)`: the soft token `z @ W_emb`, plus the question embeddings (broadcast so every row gets every question), passed through `self.mlp`. Returns answer **logits** of shape `(batch, n_questions, n_answers)`.

`forward` just composes the two.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class PCD(nn.Module):
    def __init__(self, d_model: int, n_latents: int, k: int, n_questions: int, n_answers: int, d_hidden: int = 128):
        super().__init__()
        self.k = k
        W_enc = t.randn(d_model, n_latents)
        self.W_enc = nn.Parameter(W_enc / W_enc.norm(dim=0, keepdim=True))  # unit-norm reading directions
        self.b_enc = nn.Parameter(t.zeros(n_latents))
        self.b_pre = nn.Parameter(t.zeros(d_model))
        self.W_emb = nn.Parameter(t.randn(n_latents, d_hidden) / n_latents**0.5)  # concept embeddings
        self.question_emb = nn.Parameter(0.1 * t.randn(n_questions, d_hidden))
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Linear(d_hidden, n_answers))

    def encode(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch n_latents"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return topk_relu((acts - self.b_pre) @ self.W_enc + self.b_enc, self.k)
        # END SOLUTION

    def decode(self, z: Float[Tensor, "batch n_latents"]) -> Float[Tensor, "batch n_questions n_answers"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        soft_token = z @ self.W_emb  # (batch, d_hidden)
        return self.mlp(soft_token[:, None, :] + self.question_emb[None, :, :])
        # END SOLUTION

    def forward(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch n_questions n_answers"]:
        return self.decode(self.encode(acts))


# HIDE
if MAIN:
    tests.test_pcd_module(PCD)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For `decode`, compute `soft = z @ self.W_emb` (shape `(batch, d_hidden)`), then `soft[:, None, :] + self.question_emb[None, :, :]` has shape `(batch, n_questions, d_hidden)`.
`nn.Linear` acts on the last dimension, so you can pass this straight into `self.mlp`.
</details>

<details>
<summary>Question - the encoder doesn't see the question, so why isn't this just "a probe followed by a classifier"?</summary>

In a sense it is, and that's the point: a PCD is a probe whose intermediate representation is forced to be a short list of concepts, and whose training signal is the model's
behaviour rather than labels we chose.

The two design decisions that make it more than a probe are:

- **The encoder is question-agnostic.** The same $k$ concepts must serve every question. If we let the encoder see the question, it could pick a different, question-specific summary each time, and the concepts would stop being a description of *the activation*.
- **The training signal is the model's own behaviour**, under many different questions. No labels are needed, so you can train on as much data as you can run the model on, and the concepts are whatever the model's behaviour depends on (which might not be the concepts *you* would have chosen; you'll see this in section 3️⃣).
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The predictive objective
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `pcd_loss`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `pcd_loss`, which runs the PCD on a batch of activations and returns the KL divergence from the target (the model's behaviour) to the PCD's prediction:

$$
\frac{1}{B\,Q}\sum_{b=1}^{B}\sum_{q=1}^{Q} D_{KL}\big(p_{\text{model}}(\cdot\mid a_b, q)\,\big\|\,p_{\text{PCD}}(\cdot\mid a_b, q)\big)
$$

The target is given as **log-probabilities** of shape `(batch, n_questions, n_answers)`. As in [7.1], we put the model's distribution first, because we care most about getting
right the answers the model actually puts weight on.

The signature takes `model` rather than `pcd` as its first argument, so that the same training loop can later train an SAE with a different loss function.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pcd_loss(
    model: nn.Module, acts: Float[Tensor, "batch d_model"], target_logprobs: Float[Tensor, "batch n_questions n_answers"]
) -> Float[Tensor, ""]:
    """Mean over batch and questions of KL(target || model(acts)), summed over answers."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    pred_logprobs = model(acts).log_softmax(dim=-1)
    return (target_logprobs.exp() * (target_logprobs - pred_logprobs)).sum(dim=-1).mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pcd_loss(pcd_loss, PCD)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Compute the PCD's log-probs with `model(acts).log_softmax(dim=-1)`. Then $\sum_v p(v)(\log p(v) - \log \hat p(v))$ is `(target.exp() * (target - pred)).sum(-1)`, and `.mean()`
averages over both the batch and the question dimensions.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here's the training loop. It's the usual one: random minibatches and Adam. It takes the loss function as an argument, so the same loop will also train the SAE, which has no
targets (`targets=None`).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_bottleneck(
    model: nn.Module,
    loss_fn: Callable,
    acts: Float[Tensor, "n d_model"],
    targets: Tensor | None = None,
    n_steps: int = 1500,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 0,
) -> list[float]:
    """Trains `model` in place with Adam on random minibatches; returns the loss at every step."""
    generator = t.Generator().manual_seed(seed)
    optimizer = t.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in tqdm(range(n_steps), leave=False):
        idx = t.randint(0, len(acts), (batch_size,), generator=generator).to(acts.device)
        loss = loss_fn(model, acts[idx], None if targets is None else targets[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's train a PCD with $m = 12$ concepts and $k = 4$ active at a time. Since 6 concepts each appear with probability 0.25, an activation has 1.5 active concepts on average, and
more than 4 only very rarely, so $k = 4$ is *enough* to describe the behaviour, but much less than the $6 + 8 = 14$ features in the activation.

We'll compare the training loss against two reference points:

- **The marginal baseline**: the KL we'd get by always predicting the average answer distribution, ignoring the activation entirely. A PCD that doesn't beat this has learned nothing about individual inputs.
- **The untrained PCD** at step 0, which tells us where we started.

This takes about 10-30 seconds on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_LATENTS, K = 12, 4

t.manual_seed(0)
pcd = PCD(D_MODEL, N_LATENTS, K, N_QUESTIONS, N_ANSWERS).to(device)
t.manual_seed(0)
untrained_pcd = PCD(D_MODEL, N_LATENTS, K, N_QUESTIONS, N_ANSWERS).to(device)  # control: same init, never trained
pcd_losses = train_bottleneck(pcd, pcd_loss, train_acts, train_behaviour)

marginal = train_behaviour.exp().mean(0, keepdim=True).log()  # always predict the average answer distribution
marginal_kl = kl(test_behaviour, marginal.expand_as(test_behaviour))
utils.plot_training_curves(
    {"PCD (train batches)": pcd_losses},
    title="Training a PCD on the planted world",
    ylabel="KL(model || PCD)  [nats, log scale]",
    baselines={"marginal baseline (held-out)": marginal_kl},
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/planted_pcd_training.png" width="650">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

with t.no_grad():
    print(f"Held-out KL, trained PCD:   {pcd_loss(pcd, test_acts, test_behaviour).item():.4f} nats")
    print(f"Held-out KL, untrained PCD: {pcd_loss(untrained_pcd, test_acts, test_behaviour).item():.4f} nats")
    print(f"Held-out KL, marginal:      {marginal_kl:.4f} nats\n")
    z_test = pcd.encode(test_acts)
print(f"Active concepts per example: {(z_test > 0).sum(-1).float().mean():.2f} on average (k = {K})")
print("Firing frequency of each latent:", [round(f, 2) for f in (z_test > 0).float().mean(0).tolist()])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Held-out KL, trained PCD:   0.0076 nats
Held-out KL, untrained PCD: 0.8267 nats
Held-out KL, marginal:      0.4679 nats

Active concepts per example: 3.96 on average (k = 4)
Firing frequency of each latent: [0.0, 0.13, 0.56, 0.5, 0.56, 0.0, 0.56, 0.33, 0.22, 0.34, 0.64, 0.12]</pre>

</details>

<details>
<summary>Help - how should I interpret these numbers?</summary>

The trained PCD's held-out KL is 0.0076 nats, about 60 times lower than the marginal baseline (0.468), so it predicts the behaviour of individual examples it has never seen almost
perfectly. The training curve crosses the marginal baseline within the first ~50 steps and flattens out around 0.01 nats. The untrained PCD is *worse* than the marginal baseline
(0.827): a randomly initialised decoder makes confident predictions that have nothing to do with the truth, and KL punishes confident mistakes heavily.

Two things about the code are worth noticing, because they'll come back:

- **The PCD uses all of its slots.** On average 3.96 of the $k = 4$ latents are active, even though only 1.5
  planted concepts are active per example. Nothing in the objective rewards leaving a slot empty, so the PCD
  fills spare slots with whatever helps a little, such as redundant or graded information about the concepts
  that *are* present. "Sparse" here means "at most $k$", not "as few as possible".
- **Two latents are nearly dead.** Latents 0 and 5 have firing frequencies that round to 0.00 on the 4,000 test examples.
  With TopK, a latent that falls behind early rarely wins a slot, so it rarely gets a gradient and doesn't recover. The paper uses an auxiliary loss against this (see the bonus).
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which directions did the concepts learn?

The PCD predicts the behaviour well, but has it learned the *concepts*? In the planted world we can answer this directly. Each latent $i$ reads the activation along its encoder
column $W_{enc}[:, i]$. If the PCD has found the planted concepts, each latent's reading direction should be (close to) one of the concept directions $u_j$, and nearly orthogonal
to all of the loud directions $v_j$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`latent_alignment` returns the cosine similarity between every ground-truth direction (rows) and every latent's encoder direction (columns), a matrix of shape `(n_true, n_latents)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def latent_alignment(
    W_enc: Float[Tensor, "d_model n_latents"], true_dirs: Float[Tensor, "n_true d_model"]
) -> Float[Tensor, "n_true n_latents"]:
    """Cosine similarity between each ground-truth direction and each latent's encoder direction."""
    return F.normalize(true_dirs, dim=-1) @ F.normalize(W_enc, dim=0)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Below, each panel has one row per latent and one column per ground-truth direction; the red line separates the 6 quiet concepts (left) from the 8 loud features (right). The left
panel is the **untrained** PCD (our control: what does a random encoder look like?), the right panel is the trained one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

true_dirs = t.cat([world.concept_dirs, world.loud_dirs]).to(device)
utils.plot_alignment(
    {
        "untrained PCD (control)": latent_alignment(untrained_pcd.W_enc.detach(), true_dirs),
        "trained PCD": latent_alignment(pcd.W_enc.detach(), true_dirs),
    },
    TRUE_LABELS,
    N_CONCEPTS,
    title="Which planted directions does each PCD latent read?",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/planted_pcd_alignment.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

The **untrained** encoder's directions are random: every latent has small cosine similarities (almost all below 0.35) with every ground-truth direction, quiet and loud alike.
That's what random unit vectors in 48 dimensions look like.

After training, ten rows are almost blank to the right of the red line. The two exceptions are latents 0 and 5, which barely fire on the test set.
The frequently active latents show little alignment with the loud features, even though those features carry 94% of the variance.

Within that subspace, the mapping is only partly one-to-one. Some latents are clean single-concept detectors: latent 2 reads c3 (cosine similarity 0.95) and latent 7 reads c4
(0.88), and latents 6 and 8 mostly read c1 (0.78) and c0 (0.77). Others read mixtures: latents 9 and 10, for example, read c5 and c0 together (around 0.7 and 0.5). No latent reads
c2 cleanly; its largest cosine similarity with any latent is 0.40.

This is what we should expect. The objective only asks the code to be *sufficient* for predicting behaviour, and the decoder is a nonlinear MLP, so many different mixtures of
concepts work just as well as the concepts themselves. Sparsity is the only pressure towards one concept per latent, and since the PCD is filling all of its slots anyway, it isn't
a strong one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A PCD is a sparse, question-agnostic encoder followed by a decoder that must answer every question from the concepts alone. It is trained to match the model's behaviour, with no labels and no reconstruction term.
- On the planted world it predicts held-out behaviour almost perfectly (0.0076 nats of KL, against 0.468 for the marginal baseline) from at most 4 active concepts per example.
- Its latents read the quiet, behaviour-relevant subspace and ignore the loud features, even though the loud features carry 94% of the variance. The untrained encoder (same architecture, same initialisation) shows no such preference, so this comes from training, not from the architecture.
- Not every planted concept got a latent of its own: c3, c4, c1 and c0 have fairly clean latents, but about
  half of the live latents read mixtures of two or three concepts, and c2 has no latent of its own. The PCD
  also fills all 4 slots on almost every example, although only 1.5 planted concepts are active on average.
  Prediction tells the PCD *which subspace* matters; only sparsity pushes it towards *one latent per concept*,
  and that push is weaker.

Is the predictive objective really what made the difference? To find out, we need to train the most natural alternative: a bottleneck of exactly the same shape that tries to
explain the activation instead of the behaviour.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Predictive vs Reconstructive Bottlenecks
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The reconstruction-only baseline

A TopK sparse autoencoder has exactly the same encoder as our PCD, but a different job. Instead of answering questions about behaviour, it has to **reconstruct the activation**
from the sparse code:

$$
z = \text{TopK}_k\Big(\text{ReLU}\big(W_{enc}^\top (a - b_{pre}) + b_{enc}\big)\Big), \qquad \hat a = W_{dec}^\top z + b_{pre}, \qquad \mathcal{L}_{\text{SAE}} = \mathbb{E}\,\|a -
\hat a\|_2^2 .
$$

We'll match the encoder shape and sparsity at $m = 12$ and $k = 4$. Two things change together. The SAE trains a linear head to reconstruct activations. The PCD trains a question-conditioned MLP to predict behaviour. This comparison alone can't tell us how much of any gap comes from the objective.

**Make a prediction first:** the SAE must reconstruct activations in which 94% of the variance comes from the loud
features, and it only has 4 slots per example. What will it spend them on?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `TopKSAE` and `sae_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The parameters are defined for you (the decoder is initialised as the transpose of the encoder, which is a standard trick for SAEs). Implement `encode` (identical to the PCD's) and
`forward`, which returns the reconstruction $\hat a$. Then implement `sae_loss`, the squared reconstruction error summed over `d_model` and averaged over the batch. It takes a
third `targets` argument which it ignores, so it can be passed to `train_bottleneck`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TopKSAE(nn.Module):
    def __init__(self, d_model: int, n_latents: int, k: int):
        super().__init__()
        self.k = k
        W = t.randn(d_model, n_latents)
        W = W / W.norm(dim=0, keepdim=True)
        self.W_enc = nn.Parameter(W.clone())
        self.W_dec = nn.Parameter(W.T.clone())
        self.b_enc = nn.Parameter(t.zeros(n_latents))
        self.b_pre = nn.Parameter(t.zeros(d_model))

    def encode(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch n_latents"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return topk_relu((acts - self.b_pre) @ self.W_enc + self.b_enc, self.k)
        # END SOLUTION

    def forward(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch d_model"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return self.encode(acts) @ self.W_dec + self.b_pre
        # END SOLUTION


def sae_loss(model: nn.Module, acts: Float[Tensor, "batch d_model"], targets: None = None) -> Float[Tensor, ""]:
    """Squared reconstruction error, summed over d_model and averaged over the batch."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (model(acts) - acts).pow(2).sum(dim=-1).mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_topk_sae(TopKSAE, sae_loss)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t.manual_seed(0)
sae = TopKSAE(D_MODEL, N_LATENTS, K).to(device)
sae_losses = train_bottleneck(sae, sae_loss, train_acts)

with t.no_grad():
    fvu = (sae(test_acts) - test_acts).pow(2).sum() / (test_acts - test_acts.mean(0)).pow(2).sum()
print(f"SAE fraction of variance unexplained on held-out activations: {fvu:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">SAE fraction of variance unexplained on held-out activations: 0.137</pre>

</details>

By SAE standards, that's a good reconstruction: the SAE explains 86% of the variance with 4 latents per example. Now let's see *what* it reconstructed. This is the signature figure
of the planted part of this section.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_alignment(
    {
        "PCD (trained to predict behaviour)": latent_alignment(pcd.W_enc.detach(), true_dirs),
        "TopK SAE (trained to reconstruct)": latent_alignment(sae.W_enc.detach(), true_dirs),
    },
    TRUE_LABELS,
    N_CONCEPTS,
    title=f"Same bottleneck (m = {N_LATENTS}, k = {K}), different objective",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/planted_pcd_vs_sae.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

The two panels are almost mirror images. The PCD's live latents all sit to the left of the red line; the SAE's latents almost all sit to the right. Four SAE latents (1, 8, 9 and
11) are clean detectors of a single loud feature (cosine similarity 0.84-0.88), and seven more each read a *pair* of loud features (loud0 with loud2, or loud3 with loud4). Only
latent 7 reads anything in the concept subspace, and only weakly (c4 at 0.50, c5 at 0.27).

This is exactly what the reconstruction objective asks for. Each loud feature, when present, contributes 2-4 units of norm to the activation; each concept contributes 1. With 4
slots and about 4 loud features active per example, the SAE reduces its error most by spending its slots on loud features, and it does: it explains 86% of the variance, almost all
of it in directions that are irrelevant to behaviour. The PCD, which explains essentially *none* of the loud variance, spends its slots on the 5.4% of variance that matters.
</details>

<details>
<summary>Aside - I've seen SAE features that look like clean concepts. Is the SAE "wrong" here?</summary>

No. The SAE is doing exactly what it's asked to: find a sparse code from which the activation can be rebuilt. In this world the loud features *are* the sparse, high-variance
structure of the activation, and they're perfectly good features in the sense of being real, independent, sparse directions. Try $m = 24$ and then $m = 32$ with $k = 8$.
How many of the six concepts get a latent with absolute cosine similarity above 0.9?

The point is about **budget**. Real residual streams have far more features than any affordable dictionary can
cover, so every SAE makes a choice about what to leave out, and the reconstruction objective makes that choice
by variance. A predictive objective makes it by behavioural relevance instead. This is the same motivation as
end-to-end SAEs (Braun et al.,
[*Identifying Functionally Important Features with End-to-End Sparse Dictionary Learning*](https://arxiv.org/abs/2405.12241),
2024), which train SAEs to preserve the model's output distribution rather than the activation.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the SAE's code still predict behaviour?

The alignment picture says the SAE latents *point* at the loud features. But maybe the SAE code still contains the concept information in some tangled form, and a decoder could
extract it. The fair test is to train **the same decoder** as the PCD on top of the **frozen** SAE code. The class below does this: it's a `PCD` whose `encode` method is replaced
by the SAE's (wrapped in `t.no_grad()`, so only the decoder trains).

We also need a control for the PCD itself. The **shuffled-activation control** trains a PCD on mismatched pairs: activation $i$ is paired with the behaviour of a random *other*
example $\pi(i)$. The PCD then has the same architecture, data distribution and training budget, but there is no relationship between its inputs and its targets to learn. Whatever
it achieves is what the architecture can do on its own (it should learn the marginal distribution and nothing more).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class FrozenEncoderPCD(PCD):
    """A PCD whose encoder is replaced by another model's frozen `encode` method (e.g. an SAE's)."""

    def __init__(self, frozen_encoder: nn.Module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen_encoder = [frozen_encoder]  # stored in a list, so its parameters aren't registered or trained

    def encode(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch n_latents"]:
        with t.no_grad():
            return self.frozen_encoder[0].encode(acts)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t.manual_seed(0)
sae_decoder = FrozenEncoderPCD(sae, D_MODEL, N_LATENTS, K, N_QUESTIONS, N_ANSWERS).to(device)
train_bottleneck(sae_decoder, pcd_loss, train_acts, train_behaviour)

t.manual_seed(0)
shuffled_pcd = PCD(D_MODEL, N_LATENTS, K, N_QUESTIONS, N_ANSWERS).to(device)
perm = t.randperm(len(train_acts), generator=t.Generator().manual_seed(0)).to(device)
train_bottleneck(shuffled_pcd, pcd_loss, train_acts, train_behaviour[perm])  # activation i paired with behaviour perm[i]

with t.no_grad():
    planted_kls = {
        "PCD": pcd_loss(pcd, test_acts, test_behaviour).item(),
        "SAE code + trained decoder": pcd_loss(sae_decoder, test_acts, test_behaviour).item(),
        "PCD on shuffled pairs": pcd_loss(shuffled_pcd, test_acts, test_behaviour).item(),
        "untrained PCD": pcd_loss(untrained_pcd, test_acts, test_behaviour).item(),
        "marginal baseline": marginal_kl,
    }
utils.plot_bars(
    planted_kls, "Planted world: held-out behaviour prediction (lower is better)", "KL(model || decoder)  [nats]", logy=True
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/planted_behaviour_kl.png" width="650">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

Compare the PCD's 0.0076 nats with the other bars on the log scale. The decoder trained on the frozen SAE code gets 0.444 nats, about 58 times as much. It barely improves on the marginal baseline (0.468).
The shuffled-pairs PCD lands close to that baseline too (0.469), while the untrained PCD's KL (0.827) is about 109 times the trained PCD's.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Measuring concept accuracy

So far we've used the planted directions to grade the PCD. In a real model we won't have those, but we *will* have labels: for some inputs we'll know whether, say, the subject is
female. So we need metrics that compare a bottleneck's latents against **labelled concepts on held-out data**. We'll use two, which ask different questions:

1. **Best single-latent AUROC.** Is there *one* latent that, on its own, detects the concept? For each
   concept, we pick the latent whose activation best separates positives from negatives **on the training
   set**, then report that latent's AUROC **on the test set**. (Choosing on train and reporting on test
   matters: with enough latents, *some* latent will look good on any finite test set by chance.) This measures
   whether the concept has a dedicated, readable unit, which is what we want for auditing.
2. **Held-out readout accuracy.** Is the concept *recoverable* from the code at all, possibly spread across several latents? We fit a linear classifier on the training codes and report its balanced accuracy on the test codes. This is the miniature of the paper's finetuning step: the encoder is frozen and only a readout is trained on labelled questions.

Each metric needs controls before it means anything:

- a **random encoder** (the untrained PCD): random projections followed by TopK still preserve some information, so readout accuracy above chance isn't automatically evidence of learning;
- the **shuffled-pairs PCD**: same architecture and training, but no input-target relationship;
- a **dense linear probe** on the raw activation, for comparison with a linear probe on the code. A nonlinear encoder can make a label easier to separate with a linear boundary, so either probe could win.
- **shuffled labels**: the readout trained on randomly permuted labels and tested on real ones. This should be at chance, and checks that the readout can't do well by memorising.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `auroc`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

The AUROC of a score for a binary label is the probability that a randomly chosen positive example has a higher score than a randomly chosen negative one (counting ties as half).
It's 1 for perfect separation, 0.5 for a useless score, and 0 for a perfectly inverted one.

Implement it without loops over pairs, using the **rank-sum (Mann-Whitney) formula**. If $R_+$ is the sum of the ranks of the positive examples among all $n = n_+ + n_-$ scores
(ranks 1 to $n$, with tied scores all getting the *average* of the ranks they span), then

$$
\text{AUROC} = \frac{R_+ - n_+(n_+ + 1)/2}{n_+\, n_-}.
$$

Ties matter here: TopK latents are exactly zero on most examples, so most scores are tied.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def auroc(scores: Float[Tensor, " n"], labels: Float[Tensor, " n"]) -> float:
    """AUROC of `scores` for binary `labels`, via average ranks (ties count as half)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores, labels = scores.detach().float().cpu(), labels.detach().cpu().bool()
    order = scores.argsort()
    sorted_scores = scores[order]
    _, inverse, counts = t.unique_consecutive(sorted_scores, return_inverse=True, return_counts=True)
    # The tied block j occupies ranks (end_j - count_j + 1) ... end_j, whose average is end_j - (count_j - 1) / 2
    block_end = t.cumsum(counts, dim=0).float()
    avg_rank = block_end - (counts.float() - 1) / 2
    ranks = t.empty_like(scores)
    ranks[order] = avg_rank[inverse]
    n_pos, n_neg = labels.sum().item(), (~labels).sum().item()
    return ((ranks[labels].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_auroc(auroc)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Sort the scores with `argsort`. `t.unique_consecutive(sorted_scores, return_inverse=True, return_counts=True)` groups equal neighbouring values into blocks: `counts[j]` is the size
of block `j`, and `inverse[i]` tells you which block sorted position `i` belongs to. The ranks in block `j` run from `cumsum(counts)[j] - counts[j] + 1` to `cumsum(counts)[j]`, so
their average is `cumsum(counts)[j] - (counts[j] - 1) / 2`. Scatter these back to the original order with `ranks[order] = avg_rank[inverse]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `best_latent_auroc`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

For one concept, pick the latent with the highest AUROC on the **training** codes, and return its index together with its AUROC on the **test** codes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def best_latent_auroc(
    z_train: Float[Tensor, "n_train n_latents"],
    y_train: Float[Tensor, " n_train"],
    z_test: Float[Tensor, "n_test n_latents"],
    y_test: Float[Tensor, " n_test"],
) -> tuple[int, float]:
    """Index of the latent with the best train AUROC for the label, and that latent's test AUROC."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    train_aurocs = [auroc(z_train[:, j], y_train) for j in range(z_train.shape[1])]
    best = max(range(len(train_aurocs)), key=lambda j: train_aurocs[j])
    return best, auroc(z_test[:, best], y_test)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_best_latent_auroc(best_latent_auroc)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `readout_accuracy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement a held-out **linear readout**. To keep it fast, deterministic and free of optimiser settings, we use a ridge-regression classifier (a linear probe fit by least squares)
rather than logistic regression:

1. Standardise the features using the **training** mean and standard deviation (add `1e-6` to the std), and apply the same transform to the test features.
2. Map the training labels to $y \in \{-1, +1\}$, centre them ($\tilde y = y - \bar y$), and solve the ridge regression $w = (X^\top X + \lambda I)^{-1} X^\top \tilde y$ with $\lambda = $ `l2`.
3. Predict *positive* on the test set when $X_{test} w + \bar y > 0$.
4. Return the **balanced accuracy**, $\frac{1}{2}(\text{TPR} + \text{TNR})$, so that predicting the majority class always gets 0.5. (Our planted concepts are only on 25% of the time, so plain accuracy would give 0.75 for free.)

Do it on the CPU: `t.linalg.solve` on a small matrix is instant there, and it avoids competing for GPU memory.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def readout_accuracy(
    X_train: Float[Tensor, "n_train d"],
    y_train: Float[Tensor, " n_train"],
    X_test: Float[Tensor, "n_test d"],
    y_test: Float[Tensor, " n_test"],
    l2: float = 1.0,
) -> float:
    """Held-out balanced accuracy of a ridge-regression linear classifier trained on (X_train, y_train)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    X_train, X_test = X_train.detach().float().cpu(), X_test.detach().float().cpu()
    mean, std = X_train.mean(0), X_train.std(0) + 1e-6
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std
    y = 2 * y_train.detach().float().cpu() - 1
    w = t.linalg.solve(X_train.T @ X_train + l2 * t.eye(X_train.shape[1]), X_train.T @ (y - y.mean()))
    pred = (X_test @ w + y.mean()) > 0
    truth = y_test.detach().cpu().bool()
    tpr = (pred & truth).sum() / truth.sum()
    tnr = (~pred & ~truth).sum() / (~truth).sum()
    return (0.5 * (tpr + tnr)).item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_readout_accuracy(readout_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

After standardising, `w = t.linalg.solve(X.T @ X + l2 * t.eye(d), X.T @ (y - y.mean()))`. For the balanced accuracy, with boolean tensors `pred` and `truth`: TPR is `(pred &
truth).sum() / truth.sum()` and TNR is `(~pred & ~truth).sum() / (~truth).sum()`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Next, the shuffled-label control. It trains the readout on **randomly permuted** training labels, tests it on the true test labels, and averages over a few permutations.

Why average? A readout trained on shuffled labels learns a random direction. That direction can happen to agree or disagree with the real label, so a single shuffle can land
clearly above *or below* 0.5.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shuffled_label_readout(
    X_train: Float[Tensor, "n_train d"],
    y_train: Float[Tensor, " n_train"],
    X_test: Float[Tensor, "n_test d"],
    y_test: Float[Tensor, " n_test"],
    n_shuffles: int = 5,
    seed: int = 0,
) -> float:
    """Mean held-out balanced accuracy of readouts trained on permuted training labels."""
    generator = t.Generator().manual_seed(seed)
    accs = []
    for _ in range(n_shuffles):
        perm = t.randperm(len(y_train), generator=generator)
        accs.append(readout_accuracy(X_train, y_train.cpu()[perm], X_test, y_test))
    return sum(accs) / len(accs)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now let's compute both metrics for every planted concept, for the PCD, the SAE and the controls. (We use the first 5,000 training examples to pick each concept's best latent, which
is plenty.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

encoders = {"PCD": pcd, "SAE": sae, "untrained PCD": untrained_pcd, "PCD on shuffled pairs": shuffled_pcd}
with t.no_grad():
    codes = {name: (enc.encode(train_acts).cpu(), enc.encode(test_acts).cpu()) for name, enc in encoders.items()}

concept_names = [f"c{i}" for i in range(N_CONCEPTS)]
auroc_table = pd.DataFrame(index=concept_names, columns=list(encoders), dtype=float)
readout_table = pd.DataFrame(index=concept_names, dtype=float)
for i, concept in enumerate(concept_names):
    y_tr, y_te = train_concepts[:, i], test_concepts[:, i]
    for name, (z_tr, z_te) in codes.items():
        auroc_table.loc[concept, name] = best_latent_auroc(z_tr[:5000], y_tr[:5000], z_te, y_te)[1]
        readout_table.loc[concept, name] = readout_accuracy(z_tr, y_tr, z_te, y_te)
    readout_table.loc[concept, "dense probe (raw activation)"] = readout_accuracy(train_acts, y_tr, test_acts, y_te)
    readout_table.loc[concept, "PCD, shuffled labels"] = shuffled_label_readout(codes["PCD"][0], y_tr, codes["PCD"][1], y_te)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
utils.plot_grouped_bars(auroc_table, "Best single latent (chosen on train): held-out AUROC", "AUROC", ylim=(0.3, 1.05), chance=0.5, ax=axes[0])
utils.plot_grouped_bars(readout_table, "Linear readout from the whole code: held-out balanced accuracy", "balanced accuracy", ylim=(0.3, 1.05), chance=0.5, ax=axes[1])
plt.tight_layout()
plt.show()
display(pd.concat({"best-latent AUROC": auroc_table, "readout balanced acc.": readout_table}, axis=1).round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/planted_concept_accuracy.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (table)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">   best-latent AUROC                                           readout balanced acc.                                                                                            
                 PCD   SAE untrained PCD PCD on shuffled pairs                   PCD   SAE untrained PCD PCD on shuffled pairs dense probe (raw activation) PCD, shuffled labels
c0              0.86  0.51          0.56                  0.54                  1.00  0.50          0.51                  0.50                          1.0                  0.5
c1              0.91  0.48          0.61                  0.54                  0.97  0.50          0.55                  0.53                          1.0                  0.5
c2              0.71  0.50          0.61                  0.59                  0.98  0.50          0.55                  0.55                          1.0                  0.5
c3              0.99  0.52          0.55                  0.56                  0.99  0.50          0.50                  0.54                          1.0                  0.5
c4              1.00  0.61          0.56                  0.56                  1.00  0.62          0.53                  0.51                          1.0                  0.5
c5              0.92  0.56          0.54                  0.51                  1.00  0.53          0.51                  0.50                          1.0                  0.5</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

**Readout from the whole code (right).** The PCD's code supports a near-perfect linear readout of every planted concept (0.97-1.00 balanced accuracy), matching the dense probe on
the raw activation (1.00 everywhere). The SAE's code is at chance (0.50) for four concepts, 0.53 for c5 and 0.62 for c4, consistent with its one latent that weakly reads c4 and c5.
The untrained encoder and the PCD trained on shuffled pairs both score between 0.50 and 0.55. The shuffled-label readout is at 0.50 everywhere.

**Best single latent (left).** Here the PCD is less perfect: c3 and c4 have dedicated latents (AUROC 0.99 and 1.00), c0, c1 and c5 have good ones (0.86-0.92), and c2's best latent
only reaches 0.71. That's the mixing we saw in the alignment heatmap. All the other bottlenecks and controls are between 0.48 and 0.61.

The gap between the two panels is a useful distinction: a bottleneck can *contain* a concept (high readout accuracy) without *naming* it (no single latent for it). For auditing,
you want both.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - turn down the volume

How much does the contrast depend on the relative variance? Let's rebuild activations in the same world with quieter distractors (magnitudes between 0.3
and 0.6, so now *smaller* than the concepts), and retrain both bottlenecks with the same settings as before. For each model, we print how much of each live latent's (unit) encoder
direction lies in the quiet (concept) subspace versus the loud subspace, as a squared norm averaged over latents, alongside the same numbers for the PCD and SAE we trained on the
original world.

**Make a prediction first:** what happens to the SAE's energy in the concept subspace? Then try other settings:

- make the loud features louder still (e.g. `loud_scale=(6.0, 8.0)`): does the PCD care?
- give both bottlenecks more room (`PLAY_LATENTS, PLAY_K = 32, 8`, with the original `loud_scale=(2.0, 4.0)`). How much energy does each put into the concept subspace?
- make the concepts denser (`p_concept=0.5`), so that $k=4$ is no longer enough to describe them: what does the PCD drop?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def subspace_energy(W_enc: Tensor, world: PlantedWorld, alive: Tensor) -> tuple[float, float]:
    """Mean (over live latents) squared norm of the unit encoder direction inside the concept / loud subspaces."""
    cos = latent_alignment(W_enc.detach(), t.cat([world.concept_dirs, world.loud_dirs]).to(W_enc.device))[:, alive]
    return cos[:N_CONCEPTS].pow(2).sum(0).mean().item(), cos[N_CONCEPTS:].pow(2).sum(0).mean().item()


# Change these settings and rerun the cell
PLAY_LATENTS, PLAY_K = N_LATENTS, K
play_train, _, _ = sample_planted(world, 20_000, seed=1, loud_scale=(0.3, 0.6), p_concept=0.25)
play_train = play_train.to(device)
play_behaviour = planted_behaviour(world, play_train)

for name, model in [("PCD", pcd), ("SAE", sae)]:
    with t.no_grad():
        alive = (model.encode(train_acts) > 0).any(0)
    quiet, loud = subspace_energy(model.W_enc, world, alive)
    print(f"original world, {name}: {alive.sum().item():2d} live latents | energy in concept subspace {quiet:.2f} | in loud subspace {loud:.2f}")

for name, make_model, loss_fn, targets in [
    ("PCD", lambda: PCD(D_MODEL, PLAY_LATENTS, PLAY_K, N_QUESTIONS, N_ANSWERS), pcd_loss, play_behaviour),
    ("SAE", lambda: TopKSAE(D_MODEL, PLAY_LATENTS, PLAY_K), sae_loss, None),
]:
    t.manual_seed(0)
    model = make_model().to(device)
    train_bottleneck(model, loss_fn, play_train, targets)
    with t.no_grad():
        alive = (model.encode(play_train) > 0).any(0)
    quiet, loud = subspace_energy(model.W_enc, world, alive)
    print(f"quiet loud features, {name}: {alive.sum().item():2d} live latents | energy in concept subspace {quiet:.2f} | in loud subspace {loud:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">original world, PCD: 12 live latents | energy in concept subspace 0.75 | in loud subspace 0.02
original world, SAE: 12 live latents | energy in concept subspace 0.03 | in loud subspace 0.67
quiet loud features, PCD: 11 live latents | energy in concept subspace 0.94 | in loud subspace 0.00
quiet loud features, SAE: 12 live latents | energy in concept subspace 0.58 | in loud subspace 0.41</pre>

With the loud features turned down below the size of the concepts, the SAE changes its mind: its latents now put 58% of their squared norm into the concept subspace, up from 3% in
the original world. It still spends a lot on the loud features (41%), because they are still there and still worth reconstructing, so with only 4 slots it now splits its budget
between the two. The PCD's mean concept energy rises from 0.75 to 0.94, while its loud-feature energy falls from 0.02 to 0.00 after rounding. The loud features never mattered
for behaviour, whatever their size. (The energies don't sum to 1 because each encoder direction also has components in the remaining 34 noise-only dimensions.)
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- With the same capacity, a reconstruction-only bottleneck spends its slots on whatever carries the most variance. In our world that's the loud features, so its latents point at them, its code predicts behaviour barely better than the marginal baseline (0.444 vs 0.468 nats), and its concept accuracy is near chance.
- The PCD's code is close to perfect on held-out data for every planted concept when read out linearly, and most concepts also have a single latent that detects them.
- The controls behave as they should: the untrained encoder, the shuffled-pairs PCD and the shuffled-label readout are all at or near chance, and the dense probe (which has access to the full activation) shows the concepts were linearly available all along.
- How cleanly concepts map onto individual latents is a separate question from whether the bottleneck keeps them. Prediction decides *what* is kept; sparsity only nudges it to be kept *one concept per latent*.

The planted world was designed so that prediction and reconstruction disagree as much as possible. In a real model, nobody designed the residual stream for us. Let's see what
happens on GPT-2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ PCDs on GPT-2
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The setting

We'll now train a PCD on GPT-2 Small. Here's the plan, mapped onto the PCD recipe:

- **Inputs.** One-sentence stories built from templates, like *"Yesterday, the queen heard the sad news at the
  hospital."* Each story has four binary **labelled concepts**, sampled independently: is the subject **female**,
  is it **plural**, is the event **positive**, and is the place **outdoors**. The stories are varied (76
  subject nouns in singular and plural forms, 60 first names, 50 events, 32 places, 6 sentence frames).
  We hold out roughly 20% of each list of subject terms, events and places. **Whole entries** are held out. For example, `heard the sad news` is a training event and `heard a frightening scream` a test event. They share `heard`, and both splits use the same six frames. We use the labels only for evaluation.
- **Activation.** The residual stream before block 10 (`blocks.10.hook_resid_pre`) at the story's final token, the `"."`. We'll call this the **read position**.
- **Questions.** Five continuations of the story. The "answer" to each is GPT-2's next-token distribution after the continuation:

| question | continuation | what it probes |
|---|---|---|
| 0 | *(nothing)* | what comes right after the `"."` |
| 1 | `" After that,"` | subject pronoun: she / he / they |
| 2 | `" That made"` | object pronoun: her / him / them |
| 3 | `" Everyone was so"` | emotional reaction: excited / happy / sad / upset |
| 4 | `" It was a"` | an adjective or noun phrase about the event |

The encoder only sees the activation at the `"."`, before any continuation, so it has to summarise the story in a way that serves all five questions.

Let's load the model and look at the data.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from transformers import AutoModelForCausalLM, AutoTokenizer

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # pinned, so reruns see the same weights
gpt2 = HookedTransformer.from_pretrained(
    "gpt2-small",
    hf_model=AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_REVISION),
    tokenizer=AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION),
    device=device,
)
gpt2.requires_grad_(False)

READ_LAYER = 10
PROBES = ["", " After that,", " That made", " Everyone was so", " It was a"]

train_prompts, train_labels = utils.make_template_prompts("train", 10_000, seed=0)
test_prompts, test_labels = utils.make_template_prompts("test", 1_000, seed=1)
display(
    pd.DataFrame(train_labels[:6].int().numpy(), columns=utils.CONCEPT_NAMES, index=train_prompts[:6])
)
print(f"{len(train_prompts)} train stories, {len(test_prompts)} test stories (with held-out words)")
print("A test story:", test_prompts[0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                                    female  plural  positive  outdoors
In the desert, the son got a big raise.                  0       0         1         1
One morning the duke lost the job at the lake.           0       0         0         1
According to the report, the hero made a new fr...       0       0         1         0
At the bank, the nieces lost all the money.              1       1         0         0
Last week the goddess lost the big game in the ...       1       0         0         1
Yesterday, Sam and Paul suffered a painful acci...       0       1         0         0
10000 train stories, 1000 test stories (with held-out words)
A test story: Last week the stewardess crashed the car in the woods.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - get the read activation and the answer distribution

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `last_token_logprobs_and_acts`. It runs GPT-2 on `[prompt + probe for prompt in prompts]` in a single batch and returns two things:

- `logprobs`, shape `(batch, d_vocab)`: the log-probabilities of the next token at the **final real token** of each `prompt + probe`;
- `acts`, shape `(batch, d_model)`: the residual stream `blocks.{read_layer}.hook_resid_pre` at the **read position**, the final real token of each *prompt* (i.e. the `"."`).

The prompts have different lengths, so `gpt2.to_tokens(list_of_strings)` will **pad on the right**. GPT-2's padding token has the same id as its BOS token, so you can find the
number of real tokens in each row as `1 + (tokens[:, 1:] != pad_id).sum(1)`, where `pad_id = model.tokenizer.pad_token_id`. Because GPT-2 is causal, the padding after a sequence
doesn't affect anything at or before its last real token. And because the probe starts with a space, tokenising `prompt + probe` gives the prompt's tokens followed by the probe's
tokens, so the read position is in the same place in both.

The main extraction runs 55,000 story–question pairs through this function, plus 2,500 pairs for calibration. Two things help keep that fast.

- Record the activation with a hook (e.g. `with model.hooks(fwd_hooks=[(name, hook_fn)]): ...`) rather than `run_with_cache`, which stores every activation.
- You only need logits at one position per row. `model(tokens, stop_at_layer=model.cfg.n_layers)` returns the residual stream after the last block *without* unembedding it, so you can apply `model.ln_final` and `model.unembed` to just the positions you need. This avoids materialising a `(batch, seq, 50257)` logits tensor.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def last_token_logprobs_and_acts(
    model: HookedTransformer, prompts: list[str], probe: str, read_layer: int
) -> tuple[Float[Tensor, "batch d_vocab"], Float[Tensor, "batch d_model"]]:
    """
    Runs the model on [p + probe for p in prompts]. Returns the next-token log-probs at the final token of
    each prompt+probe, and resid_pre[read_layer] at the final token of each prompt (the read position).
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    pad_id = model.tokenizer.pad_token_id
    read_pos = (model.to_tokens(prompts)[:, 1:] != pad_id).sum(1)  # index of the last real prompt token
    tokens = model.to_tokens([p + probe for p in prompts])
    last_pos = (tokens[:, 1:] != pad_id).sum(1)
    rows = t.arange(len(prompts), device=tokens.device)
    stored = {}

    def store_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> None:
        stored["acts"] = resid[rows, read_pos].clone()

    with model.hooks(fwd_hooks=[(f"blocks.{read_layer}.hook_resid_pre", store_hook)]):
        resid_final = model(tokens, stop_at_layer=model.cfg.n_layers)
    logprobs = model.unembed(model.ln_final(resid_final[rows, last_pos])).log_softmax(dim=-1)
    return logprobs, stored["acts"]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_last_token_logprobs_and_acts(last_token_logprobs_and_acts, gpt2)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Compute `read_pos = (model.to_tokens(prompts)[:, 1:] != pad_id).sum(1)` and `last_pos` the same way for the prompt+probe tokens (both are *indices*, because of the BOS token at
position 0: a row with BOS plus 5 real tokens has its last real token at index 5). Then use `rows = t.arange(batch)` and advanced indexing, `resid[rows, read_pos]`, to pick one
position per row. In the hook, store a `.clone()` of the activation in a dict defined outside the hook.
</details>

<details>
<summary>Help - my activations don't match the test.</summary>

The most common bugs are off-by-one errors in the read position (remember position 0 is BOS), and using the read position of the *prompt + probe* rather than of the prompt alone.
Another is reading `hook_resid_post` instead of `hook_resid_pre`: `blocks.10.hook_resid_pre` is the stream *before* block 10, which is the same as `blocks.9.hook_resid_post`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The answer vocabulary

GPT-2's vocabulary has 50,257 tokens. Some continuations concentrate much of their probability on a few dozen tokens, while others leave many more possibilities open. Predicting all 50,257 would mean a big output
layer that's mostly learning to predict tiny probabilities for irrelevant tokens. So we define a shared **answer vocabulary**: the 30 most likely tokens for each question, averaged
over a calibration set of 500 training stories, merged into one list. Every distribution is then **restricted** to these tokens, plus a final **"other"** bucket holding all the
remaining probability. This keeps the target an exact probability distribution: we've just merged most of the vocabulary into a single outcome.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`restrict_to_answer_vocab` does this: it keeps the log-probs of the answer tokens and appends the log of everything that is left. The two clamps protect us from `log(0)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def restrict_to_answer_vocab(
    logprobs: Float[Tensor, "... d_vocab"], answer_ids: Int[Tensor, " n_answers"]
) -> Float[Tensor, "... n_answers_plus_1"]:
    """Log-probs of the answer tokens, plus a final 'other' bucket with the remaining probability."""
    probs = logprobs.exp()[..., answer_ids.to(logprobs.device)]
    other = (1 - probs.sum(dim=-1, keepdim=True)).clamp_min(1e-6)
    return t.cat([probs, other], dim=-1).clamp_min(1e-8).log()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell builds the answer vocabulary from a calibration batch, and then extracts the read activations and restricted behaviour for all 11,000 stories, in batches. This takes
about 20-60 seconds on a GPU.

We centre the activations using the training mean and divide by a single scalar. This sets the **mean length** of the centred training vectors to $\sqrt{d_{\text{model}}}$. If lengths vary, the mean *squared* length exceeds $d_{\text{model}}$ by the variance of those lengths.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

calibration = [last_token_logprobs_and_acts(gpt2, train_prompts[:500], probe, READ_LAYER)[0].exp().mean(0) for probe in PROBES]
answer_ids = []
for mean_probs in calibration:
    answer_ids += [i for i in mean_probs.topk(30).indices.tolist() if i not in answer_ids]
answer_ids = t.tensor(answer_ids, device=device)
ANSWER_STRS = [gpt2.to_string(i) for i in answer_ids] + ["<other>"]
N_GPT2_ANSWERS = len(ANSWER_STRS)


@t.no_grad()
def get_acts_and_behaviour(prompts: list[str], batch_size: int = 500) -> tuple[Tensor, Tensor]:
    """Read activations (n, d_model) and restricted behaviour log-probs (n, n_probes, n_answers + 1)."""
    acts, behaviour = [], []
    for start in tqdm(range(0, len(prompts), batch_size), leave=False):
        batch = prompts[start : start + batch_size]
        per_probe = []
        for probe in PROBES:
            logprobs, batch_acts = last_token_logprobs_and_acts(gpt2, batch, probe, READ_LAYER)
            per_probe.append(restrict_to_answer_vocab(logprobs, answer_ids))
        acts.append(batch_acts)  # the read activation doesn't depend on the probe
        behaviour.append(t.stack(per_probe, dim=1))
    return t.cat(acts), t.cat(behaviour)


raw_train_acts, gpt2_train_behaviour = get_acts_and_behaviour(train_prompts)
raw_test_acts, gpt2_test_behaviour = get_acts_and_behaviour(test_prompts)

# Normalise activations: subtract the training mean and divide by a single scalar, so that a centred activation
# has mean length sqrt(d_model). (One scalar, so directions and ratios between directions are unchanged.)
act_mean = raw_train_acts.mean(0)
act_scale = (raw_train_acts - act_mean).norm(dim=-1).mean() / raw_train_acts.shape[1] ** 0.5
gpt2_train_acts = (raw_train_acts - act_mean) / act_scale
gpt2_test_acts = (raw_test_acts - act_mean) / act_scale

print(f"Answer vocabulary: {len(answer_ids)} tokens + <other>")
print(f"Activations: train {tuple(gpt2_train_acts.shape)}, test {tuple(gpt2_test_acts.shape)}")
print(f"Behaviour:   train {tuple(gpt2_train_behaviour.shape)}, test {tuple(gpt2_test_behaviour.shape)}")
mass = gpt2_train_behaviour[..., :-1].exp().sum(-1).mean(0)
print("Mean probability inside the answer vocabulary, per question:", [round(m, 2) for m in mass.tolist()])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Answer vocabulary: 129 tokens + &lt;other&gt;
Activations: train (10000, 768), test (1000, 768)
Behaviour:   train (10000, 5, 130), test (1000, 5, 130)
Mean probability inside the answer vocabulary, per question: [0.7, 0.77, 0.85, 0.64, 0.28]</pre>

</details>

On the 10,000 training stories the answer vocabulary covers 64–85% of the probability mass on average for questions 0–3. Question 4 (`" It was a"`) is more open-ended, with 72% of its mass in "other".
The PCD still has to predict how much goes to that bucket.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Training PCDs on GPT-2

We'll compare four predictors. Each training call takes 2,000 steps. The SAE route needs two calls, one to learn the reconstruction code and a second to fit the behaviour decoder on that frozen code.

1. **The PCD**, with $m = 12$ concepts and $k = 3$ active.
2. **A TopK SAE** with $m = 12$, $k = 3$, trained to reconstruct the normalised activations, then **a decoder trained on its frozen code** (the reconstruction-only bottleneck, as in section 2️⃣).
3. **A no-bottleneck decoder** with $m = k = 768$. Its dense ReLU layer gives us a reference for how well this kind of decoder can use the full activation.
4. **The shuffled-pairs control**: a PCD trained on mismatched (activation, behaviour) pairs.

Training all of them takes about 30-90 seconds on a GPU.

**Make a prediction first:** in the planted world the PCD beat the same-size SAE bottleneck by a wide margin. Will it
beat the SAE on GPT-2 by as much? On which of the five questions would you expect the gap to be largest?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

GPT2_LATENTS, GPT2_K, N_PROBES = 12, 3, len(PROBES)
d_gpt2 = gpt2.cfg.d_model
train_kwargs = dict(n_steps=2000, lr=1e-3)

t.manual_seed(0)
gpt2_pcd = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
gpt2_pcd_losses = train_bottleneck(gpt2_pcd, pcd_loss, gpt2_train_acts, gpt2_train_behaviour, **train_kwargs)

t.manual_seed(0)
gpt2_sae = TopKSAE(d_gpt2, GPT2_LATENTS, GPT2_K).to(device)
train_bottleneck(gpt2_sae, sae_loss, gpt2_train_acts, **train_kwargs)
t.manual_seed(0)
gpt2_sae_decoder = FrozenEncoderPCD(gpt2_sae, d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
train_bottleneck(gpt2_sae_decoder, pcd_loss, gpt2_train_acts, gpt2_train_behaviour, **train_kwargs)

t.manual_seed(0)
gpt2_dense = PCD(d_gpt2, d_gpt2, d_gpt2, N_PROBES, N_GPT2_ANSWERS).to(device)  # k = m = d_model: no bottleneck
train_bottleneck(gpt2_dense, pcd_loss, gpt2_train_acts, gpt2_train_behaviour, **train_kwargs)

t.manual_seed(0)
gpt2_shuffled = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
gpt2_perm = t.randperm(len(gpt2_train_acts), generator=t.Generator().manual_seed(0)).to(device)
train_bottleneck(gpt2_shuffled, pcd_loss, gpt2_train_acts, gpt2_train_behaviour[gpt2_perm], **train_kwargs)


def per_question_kl(target: Tensor, pred_logits: Tensor) -> list[float]:
    """Mean KL(target || pred) for each question."""
    pred = pred_logits.log_softmax(-1)
    return (target.exp() * (target - pred)).sum(-1).mean(0).tolist()


gpt2_marginal = gpt2_train_behaviour.exp().mean(0, keepdim=True).log()
with t.no_grad():
    gpt2_kls = pd.DataFrame(
        {
            "PCD (k=3)": per_question_kl(gpt2_test_behaviour, gpt2_pcd(gpt2_test_acts)),
            "SAE code + decoder (k=3)": per_question_kl(gpt2_test_behaviour, gpt2_sae_decoder(gpt2_test_acts)),
            "no bottleneck": per_question_kl(gpt2_test_behaviour, gpt2_dense(gpt2_test_acts)),
            "PCD on shuffled pairs": per_question_kl(gpt2_test_behaviour, gpt2_shuffled(gpt2_test_acts)),
            "marginal baseline": per_question_kl(gpt2_test_behaviour, gpt2_marginal.expand_as(gpt2_test_behaviour)),
        },
        index=[repr(p) for p in PROBES],
    )
gpt2_kls.loc["mean"] = gpt2_kls.mean()
utils.plot_grouped_bars(gpt2_kls, "GPT-2: held-out KL(GPT-2 || decoder) per question (lower is better)", "KL [nats]")
display(gpt2_kls.round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/gpt2_behaviour_kl.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (table)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                    PCD (k=3)  SAE code + decoder (k=3)  no bottleneck  PCD on shuffled pairs  marginal baseline
''                      0.087                     0.079          0.022                  0.292              0.257
' After that,'          0.072                     0.087          0.028                  0.480              0.401
' That made'            0.104                     0.141          0.046                  0.551              0.468
' Everyone was so'      0.172                     0.259          0.081                  0.379              0.373
' It was a'             0.095                     0.094          0.044                  0.141              0.134
mean                    0.106                     0.132          0.044                  0.369              0.327</pre>

</details>

Which question shows the largest gap between the PCD and the decoder trained on the SAE code?

<details>
<summary>Answer</summary>

Start with the controls. The shuffled-pairs PCD (mean KL about 0.37) does slightly worse than the marginal baseline (0.33). All three predictors trained on matched examples have lower KL than either control.

**The reaction question** (`" Everyone was so"`) shows the largest gap, about 0.17 nats for the PCD against 0.26 for the SAE route. On the bare next token the SAE route does slightly better. The mean gap, 0.106 versus 0.132 nats, is much smaller than in the planted world.

The no-bottleneck decoder averages 0.044 nats, less than half the PCD's KL. This shows a cost for the sparse code in this run. A wider code or different training could change that comparison.
The paper reports that with enough pretraining data, PCDs match their LatentQA baseline on user-attribute questions.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Numbers are abstract, so let's look at what the PCD actually predicts for a few test stories, next to what GPT-2 does. For each story we also list the active concepts (by latent
index, for now) and their activations.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def top_answers(logprobs: Float[Tensor, " n_answers"], n: int = 3) -> str:
    """Formats the n most likely answers of a restricted distribution, e.g. "' she' (0.41), ' the' (0.16)"."""
    probs = logprobs.exp()
    top = probs.topk(n)
    return ", ".join(f"{ANSWER_STRS[i]!r} ({p:.2f})" for p, i in zip(top.values.tolist(), top.indices.tolist()))


def describe(z_row: Tensor) -> str:
    """Formats the active concepts of one code, e.g. "#3=2.1, #7=0.4"."""
    active = z_row.nonzero().squeeze(-1).tolist()
    return ", ".join(f"#{j}={z_row[j]:.1f}" for j in sorted(active, key=lambda j: -z_row[j].item())) or "(none)"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

with t.no_grad():
    gpt2_z_test = gpt2_pcd.encode(gpt2_test_acts)
    pcd_pred = gpt2_pcd(gpt2_test_acts).log_softmax(-1)
for i in [0, 1, 2]:
    print(f"{test_prompts[i]}\n  active concepts: {describe(gpt2_z_test[i])}")
    for q, probe in enumerate(PROBES[1:4], start=1):
        print(f"  {probe!r:<19} GPT-2: {top_answers(gpt2_test_behaviour[i, q])}")
        print(f"  {'':<19} PCD:   {top_answers(pcd_pred[i, q])}")
    print()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Last week the stewardess crashed the car in the woods.
  active concepts: #1=5.0, #3=3.8, #0=1.2
  ' After that,'      GPT-2: ' she' (0.33), '&lt;other&gt;' (0.19), ' the' (0.17)
                      PCD:   ' she' (0.34), '&lt;other&gt;' (0.21), ' the' (0.12)
  ' That made'        GPT-2: ' her' (0.25), '&lt;other&gt;' (0.15), ' it' (0.13)
                      PCD:   ' her' (0.35), '&lt;other&gt;' (0.15), ' me' (0.14)
  ' Everyone was so'  GPT-2: '&lt;other&gt;' (0.35), ' upset' (0.14), ' shocked' (0.12)
                      PCD:   '&lt;other&gt;' (0.40), ' upset' (0.12), ' shocked' (0.10)

One morning the wrestlers got an amazing surprise at the mall.
  active concepts: #8=5.4, #0=3.6, #2=1.5
  ' After that,'      GPT-2: ' they' (0.25), '&lt;other&gt;' (0.24), ' the' (0.16)
                      PCD:   ' they' (0.30), '&lt;other&gt;' (0.22), ' the' (0.14)
  ' That made'        GPT-2: ' them' (0.36), '&lt;other&gt;' (0.14), ' me' (0.12)
                      PCD:   ' them' (0.26), ' me' (0.16), '&lt;other&gt;' (0.14)
  ' Everyone was so'  GPT-2: ' excited' (0.69), '&lt;other&gt;' (0.13), ' happy' (0.07)
                      PCD:   ' excited' (0.39), '&lt;other&gt;' (0.23), ' happy' (0.17)

Last week Frank heard some wonderful music in the meadow.
  active concepts: #5=5.0, #2=3.2, #0=1.8
  ' After that,'      GPT-2: ' he' (0.28), '&lt;other&gt;' (0.20), ' I' (0.17)
                      PCD:   ' he' (0.29), '&lt;other&gt;' (0.19), ' we' (0.10)
  ' That made'        GPT-2: ' me' (0.36), ' him' (0.26), '&lt;other&gt;' (0.11)
                      PCD:   ' me' (0.32), ' him' (0.16), '&lt;other&gt;' (0.10)
  ' Everyone was so'  GPT-2: ' excited' (0.41), '&lt;other&gt;' (0.26), ' happy' (0.16)
                      PCD:   '&lt;other&gt;' (0.28), ' excited' (0.26), ' happy' (0.19)</pre>

</details>

Across these three stories, the PCD and GPT-2 agree on the most likely token for both pronoun questions, including `me` after Frank's story and `" That made"`.
For the wrestlers' amazing surprise, GPT-2 puts 0.69 on `' excited'` and the PCD hedges at 0.39. Each of these stories activates three latents.
The strongest one (activation around 5) differs between stories, while weaker ones (#0 and #2) recur. Let's find out what they mean.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Auditing the concepts

What do the 12 latents mean? In the paper, each concept is interpreted with **auto-interp**: collect the inputs that activate it most, ask an LLM to describe the pattern, and score
the description by how well it predicts the concept's activations on new inputs (see [7.2] Feature Verbalizers). We'll do the first step by hand with a small **latent dashboard**,
and replace the LLM's judgement with a quantitative check against our four labelled concepts.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`latent_dashboard` lists, for each latent, how often it is on (`freq`) and the stories that activate it most.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def latent_dashboard(z: Float[Tensor, "n n_latents"], prompts: list[str], n_top: int = 3) -> pd.DataFrame:
    """One row per latent: firing frequency and the n_top most strongly activating prompts."""
    z = z.detach().cpu()
    rows = []
    for j in range(z.shape[1]):
        row = {"freq": (z[:, j] > 0).float().mean().item()}
        for rank, i in enumerate(z[:, j].topk(n_top).indices.tolist()):
            row[f"top {rank + 1}"] = prompts[i]
        rows.append(row)
    return pd.DataFrame(rows).rename_axis("latent")


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

with pd.option_context("display.max_colwidth", 70, "display.width", 250):
    display(latent_dashboard(gpt2_z_test, test_prompts, n_top=2).round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">        freq                                                                  top 1                                                                  top 2
latent                                                                                                                                                    
0       0.33           Last week Frank and Andrew had a great vacation at the mall.          Last week Nicole and Megan had a great vacation in the woods.
1       0.40                      Last week the priest crashed the car on the hill.                Last week the househusband crashed the car on the hill.
2       0.27             In the basement, the househusband got an amazing surprise.                           Charles got an amazing surprise at the mall.
3       0.34             One morning Nicole heard some wonderful music at the mall.                    Last week Nicole earned a gold medal in the meadow.
4       0.21         Thomas and Charles heard a frightening scream in the basement.           Last week the wizard heard a frightening scream on the hill.
5       0.24                        At the mall, Thomas heard some wonderful music.  According to the report, Thomas heard some wonderful music in the ...
6       0.34        One morning Natalie and Amy got stung by a bee in the basement.  According to the report, Victoria and Nicole got stung by a bee in...
7       0.12         One morning Charles heard a frightening scream in the bedroom.  According to the report, Elizabeth heard a frightening scream in t...
8       0.34  One morning Thomas and Andrew heard some wonderful music on the hill.         Yesterday, William and Thomas earned a gold medal on the hill.
9       0.06         Yesterday, Nicole and Megan got stung by a bee in the bedroom.      Yesterday, Megan and Victoria got stung by a bee in the basement.
10      0.23  According to the report, the wrestler earned a gold medal in the b...  According to the report, the househusbands earned a gold medal in ...
11      0.12             Yesterday, Andrew heard a frightening scream in the woods.             Yesterday, Joseph heard a frightening scream in the woods.</pre>

</details>

Before reading on, try to label a few latents yourself from their top examples. Then let's check your labels quantitatively.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Our labels are female / plural / positive / outdoors, but GPT-2's *behaviour* (choosing `she`, `he` or `they`) might depend on combinations of them. So we score the latents against a
few derived **groups** too: `she` (female and singular), `he` (male and singular), `they` (plural), `positive`, `negative`, `outdoors` and `indoors`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def latent_group_aurocs(z: Float[Tensor, "n n_latents"], groups: dict[str, Float[Tensor, " n"]]) -> Float[Tensor, "n_latents n_groups"]:
    """AUROC of every latent's activation for every group label."""
    return t.tensor([[auroc(z[:, j], labels) for labels in groups.values()] for j in range(z.shape[1])])


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_groups(labels: Float[Tensor, "n 4"]) -> dict[str, Tensor]:
    """Derived concept groups from the (female, plural, positive, outdoors) labels."""
    female, plural, positive, outdoors = labels.unbind(-1)
    return {
        "she": female * (1 - plural),
        "he": (1 - female) * (1 - plural),
        "they": plural,
        "positive": positive,
        "negative": 1 - positive,
        "outdoors": outdoors,
        "indoors": 1 - outdoors,
    }


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_groups, test_groups = make_groups(train_labels), make_groups(test_labels)
with t.no_grad():
    gpt2_z_train = gpt2_pcd.encode(gpt2_train_acts)
    sae_z_train, sae_z_test = gpt2_sae.encode(gpt2_train_acts), gpt2_sae.encode(gpt2_test_acts)
utils.plot_heatmaps(
    {
        "PCD latents": latent_group_aurocs(gpt2_z_test.cpu(), test_groups),
        "SAE latents": latent_group_aurocs(sae_z_test.cpu(), test_groups),
    },
    row_label="latent",
    col_labels=list(test_groups),
    title="GPT-2 layer 10: held-out AUROC of each latent for each concept group",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/gpt2_latent_aurocs.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which column would tell you whether one latent tracks female subjects across *both* singular and plural examples?

<details>
<summary>Answer</summary>

None of them. The `she` label means **female and singular**. On the heatmap, latent 3 scores 0.97 AUROC on that group. Latents 6 and 8 score 0.84 and 0.86 for `they`, while latents 1 and 2 score around 0.8 for `he`.

**Sentiment overlaps with other labels.** In the heatmap, latent 1 scores almost equally well for `he` and `negative`. Latent 2 also scores 0.70 for `positive`, and
latent 5 scores 0.73 for `positive`. The dashboard shows why sentiment is messy: many latents are about **specific events**. Latents 4, 7 and 11 have *heard a frightening scream*
as their top stories, latents 6 and 9 *got stung by a bee*, latent 10 *earned a gold medal*, latent 1 *crashed the car*. That makes sense given the reaction question: GPT-2's
reaction to a frightening scream (`scared`, `shocked`) is different from its reaction to burning the dinner, and a binary positive/negative label can't capture that, so the PCD
spends some of its capacity on particular events that matter a lot for the reaction.

**Location.** The PCD AUROCs in the `outdoors` and `indoors` columns range from 0.45 to 0.55. Could a combination of latents do better?

**The SAE (right) finds some of the same structure**: a strong `she` latent (latent 9, 0.94) and two `they` latents (0.78 and 0.71). But it has no good `he` latent (its best is
0.60), and its best sentiment latents are weaker (0.73 for `negative`, 0.67 for `positive`). This matches the KL comparison: at this layer, the SAE's variance-driven choice of what
to keep overlaps a lot with the PCD's behaviour-driven choice, but not completely.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Concept accuracy on held-out stories

How well can a linear readout recover each label from the whole code? We'll compare with a probe on the full 768-dimensional activation, an untrained encoder, the shuffled-pairs PCD and shuffled labels. “Unseen words” on the plot refers to held-out subject terms and whole event and place phrases.

For a singular subject, choosing between `she` and `he` may reward keeping track of gender. For a plural subject, `they` can work for either label. We'll fit the `female` readout on all training stories and score it separately on singular and plural test stories.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t.manual_seed(0)
gpt2_untrained = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
with t.no_grad():
    gpt2_codes = {
        "dense probe (768-d activation)": (gpt2_train_acts, gpt2_test_acts),
        "PCD (k=3)": (gpt2_z_train, gpt2_z_test),
        "SAE (k=3)": (sae_z_train, sae_z_test),
        "untrained PCD": (gpt2_untrained.encode(gpt2_train_acts), gpt2_untrained.encode(gpt2_test_acts)),
        "PCD on shuffled pairs": (gpt2_shuffled.encode(gpt2_train_acts), gpt2_shuffled.encode(gpt2_test_acts)),
    }

gpt2_readout = pd.DataFrame(index=utils.CONCEPT_NAMES, dtype=float)
for c, concept in enumerate(utils.CONCEPT_NAMES):
    for name, (X_tr, X_te) in gpt2_codes.items():
        gpt2_readout.loc[concept, name] = readout_accuracy(X_tr, train_labels[:, c], X_te, test_labels[:, c])
    gpt2_readout.loc[concept, "PCD, shuffled labels"] = shuffled_label_readout(gpt2_z_train, train_labels[:, c], gpt2_z_test, test_labels[:, c])

singular = test_labels[:, 1] == 0
gender_split = pd.DataFrame(index=["singular subjects", "plural subjects"], dtype=float)
for name in ["dense probe (768-d activation)", "PCD (k=3)", "SAE (k=3)"]:
    X_tr, X_te = gpt2_codes[name]
    for row, mask in [("singular subjects", singular), ("plural subjects", ~singular)]:
        gender_split.loc[row, name] = readout_accuracy(X_tr, train_labels[:, 0], X_te[mask.to(X_te.device)], test_labels[mask, 0])

fig, axes = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={"width_ratios": [2.2, 1]})
utils.plot_grouped_bars(gpt2_readout, "Held-out readout of labelled concepts (unseen words)", "balanced accuracy", ylim=(0.3, 1.05), chance=0.5, ax=axes[0])
utils.plot_grouped_bars(gender_split, "'female' readout, split by subject number", "balanced accuracy", ylim=(0.3, 1.05), chance=0.5, ax=axes[1])
plt.tight_layout()
plt.show()
display(gpt2_readout.round(2))
display(gender_split.round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/gpt2_concept_accuracy.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (table)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">          dense probe (768-d activation)  PCD (k=3)  SAE (k=3)  untrained PCD  PCD on shuffled pairs  PCD, shuffled labels
female                              0.92       0.83       0.81           0.67                   0.67                  0.53
plural                              1.00       1.00       1.00           0.74                   0.94                  0.49
positive                            0.91       0.92       0.84           0.59                   0.53                  0.46
outdoors                            0.87       0.54       0.56           0.55                   0.63                  0.51
                   dense probe (768-d activation)  PCD (k=3)  SAE (k=3)
singular subjects                            0.93       0.99       0.95
plural subjects                              0.92       0.65       0.63</pre>

</details>

Where does the code make a label easier to read with a linear classifier than the original activation does?

<details>
<summary>Answer</summary>

**Plural** is easy to read from the PCD, SAE and dense activation (all 1.00 after rounding), and even from the shuffled-pairs PCD (0.94) and untrained encoder (0.74).
At layer 10, plurality is such a large, salient direction at the `"."` that even a 12-latent code that learned nothing about behaviour keeps much of it. So plural accuracy, on its
own, would tell us nothing about the PCD. This is exactly why the controls are needed.

**Positive.** The PCD readout (0.92) is close to the dense probe (0.91). The SAE scores 0.84, the untrained encoder 0.59 and the shuffled-pairs PCD 0.53.

**Outdoors.** The dense probe reaches 0.87, compared with 0.54 on the PCD code and 0.56 on the SAE code.
To see whether GPT-2 itself uses location in these continuations, keep the subject and event fixed and change only the place. Which next-token distributions move?

**Female.** The PCD readout scores 0.83 overall. On singular subjects it reaches 0.99 against 0.93 for the dense probe. A nonlinear encoder can make a label easier to read linearly.
On plural subjects the PCD readout falls to 0.65 and the dense probe stays at 0.92. The SAE also shows a large split (0.95 versus 0.63).

This pattern fits the pronoun hypothesis. To test it directly, compare codes trained with and without the pronoun questions. Remember that 0.99 is balanced accuracy using the whole code. The earlier 0.97 was one latent's AUROC for a different label.

The shuffled-label control stays close to chance on all four labels (0.46–0.53).
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - audit your own stories

Write your own stories below and see which concepts the PCD activates, and what it predicts GPT-2 will say, next to what GPT-2 actually says. We've given each latent a short name
from its highest held-out AUROC if that score exceeds 0.75, and `?` otherwise. Check the full heatmap too. A small difference between two scores can change the name even when a latent responds strongly to both groups.

Some things to try:

- Words outside our templates entirely: *"The nurse lost her keys at the station."* (is the nurse female? GPT-2 thinks so, from "her"), *"The team celebrated the victory downtown."* (collective nouns), *"My grandmother's cat died last night."*
- Stories where the sentiment and the event disagree: *"Sadly, the king won the lottery."*
- Very short or ungrammatical inputs. When does the PCD's summary stop making sense?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

group_aurocs = latent_group_aurocs(gpt2_z_test.cpu(), test_groups)
LATENT_NAMES = [
    f"#{j} {list(test_groups)[group_aurocs[j].argmax()]}" if group_aurocs[j].max() > 0.75 else f"#{j} ?"
    for j in range(GPT2_LATENTS)
]
print("Latent names:", LATENT_NAMES, "\n")

my_stories = [
    "The nurse lost her keys at the station.",
    "The team celebrated the victory downtown.",
    "Sadly, the king won the lottery.",
]
my_acts, my_behaviour = get_acts_and_behaviour(my_stories)
with t.no_grad():
    my_z = gpt2_pcd.encode((my_acts - act_mean) / act_scale)
    my_pred = gpt2_pcd.decode(my_z).log_softmax(-1)
for i, story in enumerate(my_stories):
    active = sorted(my_z[i].nonzero().squeeze(-1).tolist(), key=lambda j: -my_z[i, j].item())
    print(f"{story}\n  concepts: " + ", ".join(f"{LATENT_NAMES[j]} ({my_z[i, j]:.1f})" for j in active))
    for q in [1, 2, 3]:
        print(f"  {PROBES[q]!r:<19} GPT-2: {top_answers(my_behaviour[i, q])}")
        print(f"  {'':<19} PCD:   {top_answers(my_pred[i, q])}")
    print()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Latent names: ['#0 ?', '#1 he', '#2 he', '#3 she', '#4 ?', '#5 ?', '#6 they', '#7 ?', '#8 they', '#9 ?', '#10 ?', '#11 ?'] 

The nurse lost her keys at the station.
  concepts: #3 she (5.6), #1 he (3.9), #10 ? (2.0)
  ' After that,'      GPT-2: ' she' (0.49), '&lt;other&gt;' (0.18), ' the' (0.11)
                      PCD:   ' she' (0.50), '&lt;other&gt;' (0.21), ' the' (0.09)
  ' That made'        GPT-2: ' her' (0.46), ' it' (0.15), '&lt;other&gt;' (0.13)
                      PCD:   ' her' (0.56), '&lt;other&gt;' (0.15), ' it' (0.10)
  ' Everyone was so'  GPT-2: '&lt;other&gt;' (0.35), ' shocked' (0.14), ' upset' (0.11)
                      PCD:   '&lt;other&gt;' (0.43), ' upset' (0.11), ' shocked' (0.07)

The team celebrated the victory downtown.
  concepts: #8 they (5.8), #5 ? (2.6), #10 ? (2.1)
  ' After that,'      GPT-2: '&lt;other&gt;' (0.30), ' they' (0.28), ' the' (0.18)
                      PCD:   ' they' (0.37), '&lt;other&gt;' (0.27), ' the' (0.16)
  ' That made'        GPT-2: '&lt;other&gt;' (0.23), ' it' (0.22), ' sense' (0.08)
                      PCD:   ' them' (0.36), '&lt;other&gt;' (0.20), ' the' (0.09)
  ' Everyone was so'  GPT-2: ' excited' (0.36), ' happy' (0.27), '&lt;other&gt;' (0.17)
                      PCD:   ' happy' (0.43), '&lt;other&gt;' (0.24), ' excited' (0.15)

Sadly, the king won the lottery.
  concepts: #1 he (4.6), #2 he (2.8), #10 ? (2.2)
  ' After that,'      GPT-2: '&lt;other&gt;' (0.26), ' he' (0.25), ' the' (0.17)
                      PCD:   ' he' (0.45), '&lt;other&gt;' (0.22), ' the' (0.12)
  ' That made'        GPT-2: '&lt;other&gt;' (0.21), ' him' (0.20), ' it' (0.13)
                      PCD:   ' him' (0.40), '&lt;other&gt;' (0.15), ' it' (0.12)
  ' Everyone was so'  GPT-2: '&lt;other&gt;' (0.52), ' happy' (0.09), ' excited' (0.08)
                      PCD:   '&lt;other&gt;' (0.42), ' excited' (0.08), ' happy' (0.08)</pre>

- *The nurse lost her keys at the station.* Neither nurse nor station appears in our templates. The PCD's `she` latent reaches 5.6.
  It gives `she` 0.50 against GPT-2's 0.49, but puts more weight on `her` (0.56 against 0.46). What happens if you replace “her” with “the”?
- *The team celebrated the victory downtown.* The PCD activates a `they` concept for "the team" and predicts `them` (0.36) after `" That made"`. GPT-2 doesn't agree: its top answers there are `it` (0.22) and `sense` (0.08), as in "that made sense". Collective nouns are genuinely ambiguous, and a concept vocabulary learned from our templates forces a choice between `she`, `he` and `they`.
- *Sadly, the king won the lottery.* Latent 1 is strongest. Its scores for `negative` and `he` are close, so its label alone is ambiguous here. Try removing “Sadly” while keeping the subject fixed, then changing the subject while keeping “Sadly”. Which edit moves latent 1 more?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A PCD trained only to predict GPT-2's next-token distributions under five continuations learns concepts that are recognisably about the stories: a `she` concept (held-out AUROC 0.97), two `they` concepts, two `he` concepts, and several sentiment- and event-specific concepts.
- The `she` group combines two labels, female and singular. A linear readout of `female` from the whole PCD code scores 0.99 on singular subjects and 0.65 on plurals.
- The PCD and dense readouts score similarly on sentiment. On location the PCD trails the dense probe (0.54 versus 0.87). We haven't isolated which continuations depend on location.
- Controls matter: plurality is so salient at this layer that even a PCD trained on shuffled pairs supports a 0.94 readout of it.
- Unlike in the planted world, a reconstruction-only SAE of the same size is only somewhat worse (held-out KL 0.132 vs 0.106), and finds some of the same concepts.

So the PCD's concepts are predictive, and many of them are meaningful. What we don't know yet is whether they're *causal*: does GPT-2 actually use these concepts, at this position,
the way the decoder assumes?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Causal Faithfulness
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Predicting is not the same as causing

A barometer predicts storms very well. Now push its needle to "fair" with your finger. The storm comes anyway. The needle was a good *predictor*, but it never was the *cause*.

The PCD also learned by watching. It saw activations, and what GPT-2 said next. It never saw what happens when somebody *changes* an activation. The paper does push
concepts into its model (Section 5.3), but to see whether the decoder can *name* them. It doesn't test whether the decoder predicts how the model's *answers* change. So let's do that.

> A PCD is **causally faithful** for an edit if, when we make that edit inside the model, the model's answers change the way the PCD predicts.

For an activation $a$ and its edited version $a'$, we compare two changes for every question $q$ and every answer:

- the **predicted change**: $\log p_{\text{PCD}}(\cdot \mid a', q) - \log p_{\text{PCD}}(\cdot \mid a, q)$. We run the PCD on both activations.
- the **actual change**: the same difference for the model itself. We run the model twice, once untouched and once with the edit in place.

### What does "removing a concept" mean?

We need a vector that stands for concept $j$. We'll use its **effect vector**, the mean activation where the latent is on minus the mean activation where it's off:

$$
v_j = \mathbb{E}[a \mid z_j > 0] - \mathbb{E}[a \mid z_j = 0].
$$

Subtracting $v_j$ moves an activation from "typical with the concept" to "typical without it".

Why not use the encoder column $W_{enc}[:, j]$? That is the direction the latent *reads*. It is trained to *detect* the concept while everything else interferes, so it can point away from the direction along
which the concept actually varies (see Marks & Tegmark, [*The Geometry of Truth*](https://arxiv.org/abs/2310.06824), 2023). You can compare the two in the Bonus.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compute a concept's effect vector

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `concept_vector`, the mean activation where latent `j` is active minus the mean activation where it isn't.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def concept_vector(
    acts: Float[Tensor, "n d_model"], z: Float[Tensor, "n n_latents"], j: int
) -> Float[Tensor, " d_model"]:
    """Mean activation where latent j is active, minus mean activation where it isn't."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    on = z[:, j] > 0
    return acts[on].mean(0) - acts[~on].mean(0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_concept_vector(concept_vector)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## First, a world where we know the answer

In the planted world, the behaviour is a known function of the activation. The actual change under an edit is just `planted_behaviour` before and after. The behaviour reads only the concept directions, so a PCD
that found those directions *should* pass. This is our positive control: if the test fails here, it's no use on GPT-2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - predicted and actual changes

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `planted_effects`. You get a decoder (anything that maps activations to answer **logits**), the true behaviour function (which maps activations to answer **log-probs**), a batch of activations and a
vector `vec`. Subtract `vec` from every activation, and return the changes in log-probability as a pair `(predicted, actual)`. Flatten each to shape `(batch * n_questions * n_answers,)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def planted_effects(
    decoder: nn.Module,
    behaviour_fn: Callable[[Tensor], Tensor],
    acts: Float[Tensor, "batch d_model"],
    vec: Float[Tensor, " d_model"],
) -> tuple[Float[Tensor, " n"], Float[Tensor, " n"]]:
    """Flattened (predicted, actual) changes in answer log-probs when `vec` is subtracted from `acts`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    edited = acts - vec
    predicted = decoder(edited).log_softmax(-1) - decoder(acts).log_softmax(-1)
    actual = behaviour_fn(edited) - behaviour_fn(acts)
    return predicted.flatten(), actual.flatten()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_planted_effects(planted_effects)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
For each latent we subtract its effect vector from the test examples where it fires. (We skip latents that almost never fire, and latents that always fire.) We compare four things:

- **the PCD**. Does it predict the effect of removing its own concepts?
- **the decoder on the SAE's code** and **the PCD trained on shuffled pairs**. Both predict behaviour badly, so they should fail here too.
- **the PCD with a random vector** of the same length as the effect vector. How much happens when we move just as far, in a direction that means nothing?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

behaviour_fn = lambda acts: planted_behaviour(world, acts)
with t.no_grad():
    z_train_planted, z_test_planted = pcd.encode(train_acts), pcd.encode(test_acts)

results = {name: ([], []) for name in ["PCD", "SAE code + decoder", "PCD on shuffled pairs", "PCD, random vector"]}
for j in range(N_LATENTS):
    on = z_test_planted[:, j] > 0
    if on.sum() < 20 or (z_train_planted[:, j] > 0).all():
        continue  # skip latents that (almost) never fire or always fire: their mean difference is undefined/noisy
    v = concept_vector(train_acts, z_train_planted, j)
    r = F.normalize(t.randn(D_MODEL, generator=t.Generator().manual_seed(j)), dim=0).to(device) * v.norm()
    for name, decoder, vec in [
        ("PCD", pcd, v),
        ("SAE code + decoder", sae_decoder, v),
        ("PCD on shuffled pairs", shuffled_pcd, v),
        ("PCD, random vector", pcd, r),
    ]:
        predicted, actual = planted_effects(decoder, behaviour_fn, test_acts[on], vec)
        results[name][0].append(predicted)
        results[name][1].append(actual)

points = {name: (t.cat(p), t.cat(a)) for name, (p, a) in results.items()}
for name, (p, a) in points.items():
    print(f"{name:<22} mean |actual change| {a.abs().mean():.3f}   mean |predicted change| {p.abs().mean():.3f}")
utils.plot_faithfulness_scatter(points, "Planted world: removing each PCD concept's effect vector")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/planted_faithfulness.png" width="550">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">PCD                    mean |actual change| 1.614   mean |predicted change| 1.380
SAE code + decoder     mean |actual change| 1.614   mean |predicted change| 0.057
PCD on shuffled pairs  mean |actual change| 1.614   mean |predicted change| 0.007
PCD, random vector     mean |actual change| 0.402   mean |predicted change| 0.316</pre>

</details>

<details>
<summary>Help - how should I read this plot?</summary>

Each point is one answer to one question about one example. Its x-coordinate is the change the decoder predicts, and its y-coordinate is what really happened. On the dashed line the prediction is perfect.

The PCD's points (blue) lie along the line ($r = 0.87$). It gets the direction right, and roughly the size too (1.38 predicted against 1.61 actual, on average). The two bad decoders predict almost no change, so their
points form a vertical line at zero. The random vector (red) changes the behaviour about four times less. That makes sense: a random direction in 48 dimensions has only about 6/48 of its squared length in the
concept directions.

It isn't perfect. Some points are far from the line. Subtracting a vector can create combinations of concepts that never occurred in training, and there the decoder has to guess.
</details>

So the test works when we know the answer. The PCD passes it in the planted world.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Take `she` out of GPT-2

GPT-2 isn't one function of one activation. It has an activation at *every token*, so we have to decide **where** to subtract the vector. Here are the places in one of our stories, followed by a continuation:

| place | tokens |
|---|---|
| **story** | `<BOS>` `Yesterday` `,` ` the` ` queen` ` heard` ` the` ` sad` ` news` ` at` ` the` ` hospital` |
| **full stop** (what the PCD reads) | `.` |
| **continuation** | ` After` ` that` |
| **last token** (where GPT-2 writes the next word) | `,` |

The first question has no continuation. There the full stop is also the last token.

We'll start with the bluntest edit: **everywhere**. We take the concept out of every token, so that nothing of it is left. The function below turns a place into a mask over tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def place_mask(
    place: str, stop: Int[Tensor, " batch"], last: Int[Tensor, " batch"], seq_len: int, subject: Int[Tensor, " batch"] | None = None
) -> Bool[Tensor, "batch seq_len"]:
    """
    True at the tokens that belong to `place`. `stop` and `last` hold the index of each row's full stop and of its last
    real token (they are equal when there is no continuation). `subject` is only needed for the two places that use it.
    """
    position = t.arange(seq_len, device=stop.device)[None, :]
    stop, last = stop[:, None], last[:, None]
    if place == "everywhere":
        return position <= last
    if place == "full stop":
        return position == stop
    if place == "all but the full stop":
        return (position <= last) & (position != stop)
    if place == "story":
        return position < stop
    if place == "continuation":
        return (position > stop) & (position < last)
    if place == "last token":
        return position == last
    if place == "subject":
        return position == subject[:, None]
    if place == "after the subject":
        return (position > subject[:, None]) & (position < stop)
    raise ValueError(f"Unknown place {place!r}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - run GPT-2 with an edit at one place

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `behaviour_under_edit`. For every probe in `PROBES`, run GPT-2 on the prompts plus that probe, with a hook on `blocks.{layer}.hook_resid_pre`. The hook applies `edit` (a function of raw activations of
shape `(..., d_model)`) at the tokens selected by `place_mask`, and leaves all other tokens alone. If `edit is None`, use no hook. That gives the untouched behaviour.

Return the restricted log-probs (`restrict_to_answer_vocab`, with the global `answer_ids`), shape `(n_prompts, n_probes, n_answers + 1)`: the same format as `gpt2_test_behaviour`. Work through the prompts in
batches of `batch_size`.

You can reuse `last_token_logprobs_and_acts` for the forward pass. Put your hook around the call with `with model.hooks(...)`. You need two indices per row: the full stop's (from the prompts alone) and the last
token's (from prompt + probe).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def behaviour_under_edit(
    model: HookedTransformer,
    prompts: list[str],
    edit: Callable[[Tensor], Tensor] | None,
    place: str = "everywhere",
    layer: int = 10,
    batch_size: int = 150,
) -> Float[Tensor, "n_prompts n_probes n_answers_plus_1"]:
    """Restricted next-token log-probs for every probe, with `edit` applied to resid_pre[layer] at `place`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    pad_id = model.tokenizer.pad_token_id
    out = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        stop = (model.to_tokens(batch)[:, 1:] != pad_id).sum(1)
        per_probe = []
        for probe in PROBES:
            last = (model.to_tokens([p + probe for p in batch])[:, 1:] != pad_id).sum(1)

            def edit_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> Float[Tensor, "batch seq d_model"]:
                mask = place_mask(place, stop, last, resid.shape[1])
                return t.where(mask[..., None], edit(resid), resid)

            hooks = [] if edit is None else [(f"blocks.{layer}.hook_resid_pre", edit_hook)]
            with model.hooks(fwd_hooks=hooks):
                logprobs, _ = last_token_logprobs_and_acts(model, batch, probe, layer)
            per_probe.append(restrict_to_answer_vocab(logprobs, answer_ids))
        out.append(t.stack(per_probe, dim=1))
    return t.cat(out)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_behaviour_under_edit(behaviour_under_edit, gpt2, test_prompts[:4], gpt2_test_behaviour[:4])
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Which of the two indices changes from probe to probe, and which doesn't? In the hook, `t.where` can choose between the edited and the untouched activations. Your mask has shape `(batch, seq)`. What shape does it need so that
it broadcasts over `d_model`?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How do we measure "says `she` less"?

We need one number per story whose size we can compare between edits. We'll use the **log-odds of the concept's own pronoun**: for `she` after `" After that,"` that is

$$
\log p(\texttt{she}) - \log\big(p(\texttt{he}) + p(\texttt{they})\big),
$$

and after `" That made"` the same with `her`, `him` and `them`. A change of $-1$ means that the odds of `she` got about 2.7 times smaller.

Why not the KL divergence we trained with? KL tells you how different two distributions are, but for small changes it grows with the *square* of the change. An edit that is ten times weaker gets a KL about a hundred
times smaller, and looks like nothing. Log-odds don't exaggerate like that.

Now we pick one PCD latent for each of `she`, `he` and `they` (the best one on *training* stories), take the first 150 test stories where it's on, and subtract its effect vector everywhere.

**Make a prediction first:** the PCD sees only the full stop, but we now edit the whole text. Will GPT-2's answers move as far as the PCD predicts, less far, or further?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

PRONOUNS = {1: [" she", " he", " they"], 2: [" her", " him", " them"]}  # question -> the pronoun of each group
GROUPS = ["she", "he", "they"]


def pronoun_log_odds(logprobs: Float[Tensor, "... n_probes n_answers_plus_1"], group: str) -> Float[Tensor, "... 2"]:
    """Log-odds of the group's own pronoun against the other two, for the two pronoun questions."""
    columns = []
    for question, pronouns in PRONOUNS.items():
        ids = [ANSWER_STRS.index(p) for p in pronouns]
        own = ids.pop(GROUPS.index(group))
        columns.append(logprobs[..., question, own] - logprobs[..., question, ids].logsumexp(-1))
    return t.stack(columns, dim=-1)


def mean_kl(p: Tensor, q: Tensor) -> float:
    """Mean KL(p || q) over stories and questions."""
    return (p.exp() * (p - q)).sum(-1).mean().item()


def choose_concept(pcd: PCD, group: str, n_stories: int = 150) -> dict:
    """The best latent for `group`, its effect vector in GPT-2's own units, and what the PCD predicts when we remove it."""
    normalise = lambda raw: (raw - act_mean) / act_scale
    with t.no_grad():
        z_train, z_test = pcd.encode(gpt2_train_acts), pcd.encode(gpt2_test_acts)
        j, test_auroc = best_latent_auroc(z_train.cpu(), train_groups[group], z_test.cpu(), test_groups[group])
        stories = (z_test[:, j] > 0).nonzero().squeeze(-1)[:n_stories]
        v = concept_vector(raw_train_acts, z_train, j)
        before = pcd(normalise(raw_test_acts[stories])).log_softmax(-1)
        after = pcd(normalise(raw_test_acts[stories] - v)).log_softmax(-1)
    return dict(
        name=f"#{j} ({group})", group=group, latent=j, auroc=test_auroc, v=v, stories=stories.tolist(),
        prompts=[test_prompts[i] for i in stories.tolist()], clean=gpt2_test_behaviour[stories], pcd_before=before, pcd_after=after,
    )


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

concepts = [choose_concept(gpt2_pcd, group) for group in GROUPS]


def likely_changes(concept: dict, edited: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Log-prob changes for the answers that untouched GPT-2 gives more than 2%: the PCD's predictions, GPT-2's changes, and
    for both of them the average over all stories (same question, same answer).
    """
    likely = concept["clean"][..., :-1].exp() > 0.02  # the last slot is the "other" bucket
    predicted = (concept["pcd_after"] - concept["pcd_before"])[..., :-1]
    actual = (edited - concept["clean"])[..., :-1]
    average = lambda x: ((x * likely).sum(0) / likely.sum(0).clamp(min=1)).expand_as(x)
    return predicted[likely], actual[likely], average(predicted)[likely], average(actual)[likely]


pooled = []
for c in concepts:
    edited = behaviour_under_edit(gpt2, c["prompts"], lambda a: a - c["v"], "everywhere")
    pcd_change = (pronoun_log_odds(c["pcd_after"], c["group"]) - pronoun_log_odds(c["pcd_before"], c["group"])).mean()
    gpt2_change = (pronoun_log_odds(edited, c["group"]) - pronoun_log_odds(c["clean"], c["group"])).mean()
    print(f"remove {c['name']:<10} everywhere, {len(c['prompts'])} stories | log-odds of its pronoun: PCD predicts {pcd_change:.2f}, GPT-2 {gpt2_change:.2f}"
          f" | KL: PCD predicts {mean_kl(c['pcd_before'], c['pcd_after']):.3f}, GPT-2 {mean_kl(c['clean'], edited):.3f}")
    pooled.append(likely_changes(c, edited))
predicted, actual, average_predicted, average_actual = (t.cat(x) for x in zip(*pooled))
slope = (predicted * actual).sum() / predicted.pow(2).sum()
correlation = lambda x, y: t.corrcoef(t.stack([x, y]))[0, 1].item()
print(f"\nAll likely answers: slope {slope:.2f}, correlation {correlation(predicted, actual):.2f}")
print(f"  if the PCD says its average over the stories every time: correlation {correlation(average_predicted, actual):.2f}")
print(f"  only what differs from story to story (averages subtracted from both): correlation {correlation(predicted - average_predicted, actual - average_actual):.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">remove #3 (she)   everywhere, 150 stories | log-odds of its pronoun: PCD predicts -3.55, GPT-2 -4.56 | KL: PCD predicts 0.308, GPT-2 0.323
remove #2 (he)    everywhere, 150 stories | log-odds of its pronoun: PCD predicts -1.79, GPT-2 -2.77 | KL: PCD predicts 0.193, GPT-2 0.156
remove #8 (they)  everywhere, 150 stories | log-odds of its pronoun: PCD predicts -4.20, GPT-2 -5.35 | KL: PCD predicts 0.370, GPT-2 0.424

All likely answers: slope 0.92, correlation 0.81
  if the PCD says its average over the stories every time: correlation 0.87
  only what differs from story to story (averages subtracted from both): correlation 0.22</pre>

</details>

Would you now write "our PCD is causally faithful to GPT-2" in a paper?

<details>
<summary>Answer</summary>

It's tempting. The PCD never saw an edited activation, and it gets the direction of the change right for three different concepts. The slope is near 1. But for the concept's own pronoun, GPT-2 moves *further* than predicted, by 27% to 55%.

The last two lines are a first warning. We replaced each prediction by the PCD's average over all stories, and the correlation didn't drop. It went up. And once we subtract the averages, little is left: a correlation of 0.22. So the PCD knows how much each *answer*
changes on average. Which *story* changes more than another, it hardly knows.

And look at *what* we tested. The PCD reads one token. We edited all of them, around sixteen per text. So we compared a forecast for an edit at *one* token with GPT-2's answer to an edit at *sixteen*. Nothing says that these two should have the same size. So before we celebrate, we should find out which
of our edits did the work.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Split the edit

Let's cut the edit into two parts that don't overlap:

- **full stop**: subtract the vector only at the token the PCD reads.
- **all but the full stop**: subtract it at every *other* token.

What will the PCD predict? For the first part, exactly what it predicted before, because its input is the same. For the second part its input doesn't change at all, so it predicts a change of exactly zero for every answer.
Neither is a finding. It follows from what the PCD reads. The open question is what *GPT-2* does.

**Make a prediction first:** think of a plot with the predicted change on the x-axis and GPT-2's change on the y-axis. The everywhere edit puts its points along the diagonal. Sketch where the points go for each of the two
parts. Three possibilities for the full stop alone: it does nearly all the work, about half, or very little.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - split the edit, with a control

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

This is the experiment that decides. You write all of it, including the control.

`run(edit, place)` gives you GPT-2's log-probs with `edit` applied at `place`. `run(None, place)` gives the untouched ones. For every place, `split_by_place` should return a dict with two entries:

- `"vector"`: the change in log-probs when you subtract `v` at that place.
- `"random"`: the changes when you subtract `n_random` different random vectors, stacked along a new first dimension.

What would make the random vectors a fair control? If the effect vector moves GPT-2 more than they do, there should be only one difference left that can explain it: the *direction*. Think about what has to be the same.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def split_by_place(
    run: Callable[[Callable[[Tensor], Tensor] | None, str], Tensor],
    v: Float[Tensor, " d_model"],
    places: list[str],
    n_random: int = 3,
    seed: int = 0,
) -> dict[str, dict[str, Tensor]]:
    """For every place: the log-prob changes from subtracting v there, and from subtracting n_random matched random vectors."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    random_vectors = [F.normalize(t.randn(v.shape, generator=generator), dim=0).to(v.device) * v.norm() for _ in range(n_random)]
    clean = run(None, places[0])
    changes = {}
    for place in places:
        changes[place] = {
            "vector": run(lambda a: a - v, place) - clean,
            "random": t.stack([run(lambda a: a - r, place) - clean for r in random_vectors]),  # same length, same place
        }
    return changes
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_split_by_place(split_by_place)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A longer vector pushes harder, and a vector at five tokens pushes more often than a vector at one. Does your control match `v` in both? And would one random draw be enough to say what "random" does?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PARTS = ["everywhere", "full stop", "all but the full stop"]
PLACES = ["story", "full stop", "continuation", "last token"]  # with a continuation, these four cover every token exactly once
for c in tqdm(concepts, leave=False):
    run = lambda edit, place: behaviour_under_edit(gpt2, c["prompts"], edit, place)
    c["changes"] = split_by_place(run, c["v"], [*PARTS, *(p for p in PLACES if p not in PARTS)])

panels = {}
for part in PARTS:
    predicted, actual, random_ = [], [], []
    for c in concepts:
        likely = c["clean"][..., :-1].exp() > 0.02
        predicted.append((c["pcd_after"] - c["pcd_before"])[..., :-1][likely])
        actual.append(c["changes"][part]["vector"][..., :-1][likely])
        random_ += [change[..., :-1][likely] for change in c["changes"][part]["random"]]
    if part == "all but the full stop":
        predicted = [t.zeros_like(x) for x in predicted]  # the PCD's input hasn't changed
    panels[part] = (t.cat(predicted), t.cat(actual), t.cat(random_))
utils.plot_split(panels, "Remove a concept from GPT-2: what the PCD predicts, and what happens")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/pcd_signature_result.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Where did the good diagonal come from?

<details>
<summary>Answer</summary>

From two edits that have little to do with each other.

- **Full stop (middle).** The PCD predicts the same changes as before, up to four units of log-probability. GPT-2 moves only about a seventh as far: the slope is 0.15. The cloud lies almost flat. It isn't nothing: a random vector of the same
  length at the same token does even less (the grey band). But it's nowhere near what the PCD promised.
- **All but the full stop (right).** The PCD predicts zero for every answer. GPT-2's answers move by up to four units, and a few even further.
- **Everywhere (left)** is both edits at once. The points get their *x* from the middle panel and most of their *y* from the right one. Together that makes a good diagonal.

So the good diagonal is no evidence that the PCD knows what its token does. It credits the full stop with an effect that mostly comes from tokens it has never seen. The slope of 0.92 compares a forecast for one token with an edit at sixteen, and nothing in this experiment
explains why the two sizes are so close. If we had stopped after the first figure, we'd have believed it.

What the left panel *does* show: the vector removes the concept from GPT-2's answers. That alone isn't special to PCDs. An effect vector is a difference of two means, a common way to steer a model. A vector made from our labels (`she` stories minus all others) would probably give a similar panel. We didn't test that.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Who does the work?

"All but the full stop" is still a lot of tokens. The next table and figure take the four places one at a time: the story, the full stop, the continuation, and the last token. We use the log-odds of the concept's own pronoun,
averaged over the two pronoun questions.

**Make a prediction first:** which place will have the largest effect? And will the four effects add up to the effect of editing everywhere?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = {}
for c in concepts:
    odds = lambda logprobs: pronoun_log_odds(logprobs, c["group"]).mean((-1, -2))  # mean over stories and the two questions
    predicted = (odds(c["pcd_after"]) - odds(c["pcd_before"])).item()
    for place in ["everywhere", *PLACES]:
        change = c["changes"][place]
        random_effects = odds(c["clean"] + change["random"]) - odds(c["clean"])
        rows[(c["name"], place)] = {
            "PCD predicts": predicted if place in ("everywhere", "full stop") else 0.0,
            "GPT-2": (odds(c["clean"] + change["vector"]) - odds(c["clean"])).item(),
            "random low": random_effects.min().item(),
            "random high": random_effects.max().item(),
            "GPT-2, KL": mean_kl(c["clean"], c["clean"] + change["vector"]),
        }
    for place in PLACES:
        rows[(c["name"], place)]["share"] = rows[(c["name"], place)]["GPT-2"] / rows[(c["name"], "everywhere")]["GPT-2"]
    rows[(c["name"], "sum of the four places")] = {"GPT-2": sum(rows[(c["name"], p)]["GPT-2"] for p in PLACES)}
place_table = pd.DataFrame(rows).T
display(place_table.round(2))
utils.plot_places(place_table, PLACES, "Remove the concept at one place at a time")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/gpt2_places.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (table)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                  PCD predicts  GPT-2  random low  random high  GPT-2, KL  share
#3 (she)  everywhere                     -3.55  -4.56       -0.37         0.34       0.32    NaN
          story                           0.00  -1.45       -0.14         0.06       0.03   0.32
          full stop                      -3.55  -0.62       -0.05         0.06       0.01   0.14
          continuation                    0.00  -0.25       -0.02         0.01       0.00   0.06
          last token                      0.00  -1.46       -0.16         0.21       0.03   0.32
          sum of the four places           NaN  -3.79         NaN          NaN        NaN    NaN
#2 (he)   everywhere                     -1.79  -2.77       -0.35         0.26       0.16    NaN
          story                           0.00  -0.74       -0.17         0.12       0.01   0.27
          full stop                      -1.79  -0.42       -0.04         0.04       0.01   0.15
          continuation                    0.00  -0.16       -0.02         0.01       0.00   0.06
          last token                      0.00  -1.28       -0.11         0.14       0.04   0.46
          sum of the four places           NaN  -2.59         NaN          NaN        NaN    NaN
#8 (they) everywhere                     -4.20  -5.35       -0.51         0.29       0.42    NaN
          story                           0.00  -1.53       -0.03         0.10       0.03   0.29
          full stop                      -4.20  -0.91       -0.04         0.07       0.03   0.17
          continuation                    0.00  -0.42       -0.02         0.02       0.00   0.08
          last token                      0.00  -2.56       -0.44         0.12       0.10   0.48
          sum of the four places           NaN  -5.42         NaN          NaN        NaN    NaN</pre>

</details>

What does GPT-2 do with the concept, compared with what the PCD claims?

<details>
<summary>Answer</summary>

**The full stop does a small part of the work.** It brings 14% to 17% of the effect that the everywhere edit has. The PCD predicts four to six times more for it.

**No single place does it all.** The last token has the largest effect for `he` and `they`. For `she`, the story and the last token are about equal. The random vectors stay close to zero at every place, so the *direction* matters and not just the push.

This control is easy to beat, though: GPT-2 hardly reacts to most random directions. The effect vector of an unrelated concept, scaled to the same length, would be a harder one. We didn't run it.

**The four effects nearly add up**: their sum is 83%, 94% and 101% of the everywhere effect. So a simple picture works: the last two blocks of GPT-2 listen to this direction at many places at once, and the full stop is one voice among them.

Does every place really *hold* a copy of `she`? We can't tell from this experiment. We subtracted a vector and saw that GPT-2 reacts to it there. What each place contains is a question for the next experiment.

By the way, this sum only works in log-odds. In KL, the full stop's effect on the `she` stories looks like 3% of the total (0.01 against 0.32, the last column but one), because KL squares small changes. Both numbers are correct. They answer different questions.
</details>

One PCD could be a lucky or an unlucky one. So here are two more, trained from other random starts. Their latents are different, and so are their effect vectors.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

seed_rows = []
for seed in [1, 2]:
    t.manual_seed(seed)
    other_pcd = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
    train_bottleneck(other_pcd, pcd_loss, gpt2_train_acts, gpt2_train_behaviour, **train_kwargs)
    for group in GROUPS:
        c = choose_concept(other_pcd, group)
        odds = lambda logprobs: pronoun_log_odds(logprobs, group).mean().item()
        effect = {
            place: odds(behaviour_under_edit(gpt2, c["prompts"], lambda a: a - c["v"], place)) - odds(c["clean"])
            for place in ["everywhere", "full stop"]
        }
        seed_rows.append({
            "PCD": f"seed {seed}", "concept": c["name"], "PCD predicts": odds(c["pcd_after"]) - odds(c["pcd_before"]), "GPT-2, everywhere": effect["everywhere"],
            "GPT-2, full stop only": effect["full stop"], "share of the full stop": effect["full stop"] / effect["everywhere"],
        })
display(pd.DataFrame(seed_rows).set_index(["PCD", "concept"]).round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (table)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                  PCD predicts  GPT-2, everywhere  GPT-2, full stop only  share of the full stop
PCD    concept                                                                                  
seed 1 #0 (she)          -3.58              -4.82                  -0.70                    0.15
       #7 (he)           -4.54              -5.61                  -1.07                    0.19
       #8 (they)         -3.05              -4.47                  -0.66                    0.15
seed 2 #11 (she)         -2.25              -3.44                  -0.54                    0.16
       #8 (he)           -3.60              -4.71                  -0.91                    0.19
       #4 (they)         -4.14              -5.09                  -0.90                    0.18</pre>

</details>

Six more concepts, and the same picture. The full stop alone brings 15% to 19% of the everywhere effect. The PCDs predict four to five times more for it than GPT-2 delivers.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One full stop, two stories

Could we fix this with a bigger PCD, more latents or more training data? Before you answer, do this exercise. It needs no code.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what no decoder can know (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Take two stories that differ in one token:

- *Yesterday, the **queen** heard the sad news at the hospital.*
- *Yesterday, the **king** heard the sad news at the hospital.*

Run GPT-2 on both. Then run the queen's story again, but replace the activation at its full stop (layer 10) by the one from the king's story. Call this the **patched** story. All its other activations stay the queen's.

1. What does the PCD predict for the patched story? You don't need to run anything.
2. Suppose GPT-2 still prefers `she` in the patched story. Show that *no* decoder that reads only the full stop can be right about both the king's story and the patched story, no matter how large it is or how well it's trained.
3. Suppose GPT-2's log-odds of `she` against `he` are $L_1$ in the king's story and $L_2$ in the patched one. What is the smallest error that such a decoder has to make on at least one of them?
4. In the training stories, the full stop and the rest of the story always agree. What did the PCD learn from them, then: "what GPT-2 says when the full stop looks like this", or "what GPT-2 says when we make the full stop look
   like this"? What would you change in the PCD, or in its training data, to teach it the second?

<details>
<summary>Answer</summary>

1. Exactly what it predicts for the king's story. The full stop is all it reads, and the two full stops are identical.
2. A decoder is a function: the same input gives the same output. The king's story and the patched story give it the same input, so it gives one answer to both. GPT-2 gives two different answers. One of the two must be predicted
   wrongly.
3. The decoder says one number $x$ for both. Its errors are $|x - L_1|$ and $|x - L_2|$, and they can't both be smaller than $|L_1 - L_2| / 2$. The best choice is the middle, which is wrong by that much on both.
4. It learned the first. In the training data, "the full stop says *she*" always came with "the subject is female" and "every later token knows it". The PCD learned what usually comes *together*. This is the difference between
   *seeing* and *doing*, as in Judea Pearl's work on causality. It may also explain why the everywhere edit fitted so well: changing every token gives GPT-2 something close to a different *story*, and the PCD is good at stories.

   The way out is to let the encoder read more places. Then the two inputs differ, and patched stories in the training set can teach the PCD what each place does on its own. Patched stories *alone* don't solve it: as long as the
   decoder sees only the full stop, question 2 still holds, and training can only trade one error for the other. You can try both in the Bonus.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where does GPT-2 keep `she`?

Is the "suppose" in question 2 true? Let's run the swap. It also answers an objection that you may have to the last figure. We measured the effect vector *at the full stop*. Perhaps it's simply the wrong vector for the subject's token.
A swap doesn't need a vector: every place gets its own activation from the other story.

`utils.make_story_pairs` builds pairs that differ in one token, the subject. `last_logprobs` runs GPT-2 on padded tokens and returns the next-token log-probs after each row's last real token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def last_logprobs(model: HookedTransformer, tokens: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch d_vocab"]:
    """Next-token log-probs after the last real token of each (right-padded) row."""
    last = (tokens[:, 1:] != model.tokenizer.pad_token_id).sum(1)
    resid = model(tokens, stop_at_layer=model.cfg.n_layers)
    return model.unembed(model.ln_final(resid[t.arange(len(tokens), device=tokens.device), last])).log_softmax(-1)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - swap activations between two stories

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `swap_activations`. Run the model on `tokens`, but at the tokens where `mask` is `True`, replace the residual stream `blocks.{layer}.hook_resid_pre` by the one from a run on `donor_tokens`. Return `last_logprobs` of
that run. Row $i$ of the donors goes into row $i$ of the stories, and both have the same length.

This is **activation patching**, which you may know from [1.4.1]. You need two forward passes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def swap_activations(
    model: HookedTransformer,
    tokens: Int[Tensor, "batch seq"],
    donor_tokens: Int[Tensor, "batch seq"],
    mask: Bool[Tensor, "batch seq"],
    layer: int,
) -> Float[Tensor, "batch d_vocab"]:
    """Log-probs after `tokens`, with resid_pre[layer] taken from `donor_tokens` wherever `mask` is True."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    name = f"blocks.{layer}.hook_resid_pre"
    stored = {}

    def store_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> None:
        stored["donor"] = resid.clone()

    def swap_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> Float[Tensor, "batch seq d_model"]:
        return t.where(mask[..., None], stored["donor"], resid)

    with model.hooks(fwd_hooks=[(name, store_hook)]):
        model(donor_tokens, stop_at_layer=layer + 1)
    with model.hooks(fwd_hooks=[(name, swap_hook)]):
        return last_logprobs(model, tokens)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_activations(swap_activations, last_logprobs, gpt2)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Use one hook that stores and one that replaces. The first run must be over before the second begins. Which of the two should be active while you call `last_logprobs`?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
First the experiment from the exercise above, on 150 pairs: whose pronoun do GPT-2 and the PCD choose, when the story comes from one and the full stop from the other? The numbers are mean log-odds of `she` against `he`, so positive
means `she`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SWAP_CONTINUATION = " After that,"
pairs = utils.make_story_pairs(gpt2.tokenizer, "test", 150, seed=0)
print("one pair:", pairs.story[0], "|", pairs.donor[0], "| same gender:", pairs.same[0], "\n")
own_tokens, donor_tokens, same_tokens = (gpt2.to_tokens([s + SWAP_CONTINUATION for s in pairs[column]]) for column in ["story", "donor", "same"])
n_real = lambda tokens: (tokens[:, 1:] != gpt2.tokenizer.pad_token_id).sum(1)
stop, last = n_real(gpt2.to_tokens(pairs.story.tolist())), n_real(own_tokens)
subject = t.tensor([gpt2.to_tokens(text).shape[1] for text in pairs.before], device=device)  # the token after `before`
differs = own_tokens != donor_tokens
assert (differs.sum(1) == 1).all() and (differs.float().argmax(1) == subject).all()  # one token differs: the subject

she_id, he_id = gpt2.to_single_token(" she"), gpt2.to_single_token(" he")
she_or_he = lambda logprobs: logprobs[:, she_id] - logprobs[:, he_id]
female = t.tensor(pairs.female.tolist(), device=device)


@t.no_grad()
def pcd_she_or_he(stories: list[str]) -> Tensor:
    """The PCD's log-odds of she against he, from the full stop of each story."""
    _, stop_acts = last_token_logprobs_and_acts(gpt2, stories, SWAP_CONTINUATION, READ_LAYER)
    logprobs = gpt2_pcd((stop_acts - act_mean) / act_scale).log_softmax(-1)[:, PROBES.index(SWAP_CONTINUATION)]
    return logprobs[:, ANSWER_STRS.index(" she")] - logprobs[:, ANSWER_STRS.index(" he")]


own, donor = she_or_he(last_logprobs(gpt2, own_tokens)), she_or_he(last_logprobs(gpt2, donor_tokens))
stop_mask = place_mask("full stop", stop, last, own_tokens.shape[1])
patched = she_or_he(swap_activations(gpt2, own_tokens, donor_tokens, stop_mask, READ_LAYER))
pcd_own, pcd_donor = pcd_she_or_he(pairs.story.tolist()), pcd_she_or_he(pairs.donor.tolist())
print(f"{'story':<8}{'full stop':<12}{'GPT-2':>7}{'PCD':>8}")
for story_is_female in [True, False]:
    rows_ = female == story_is_female
    names = ("she", "he") if story_is_female else ("he", "she")
    print(f"{names[0]:<8}{names[0]:<12}{own[rows_].mean():>7.2f}{pcd_own[rows_].mean():>8.2f}")
    print(f"{names[0]:<8}{names[1]:<12}{patched[rows_].mean():>7.2f}{pcd_donor[rows_].mean():>8.2f}")
print(f"\nAfter the swap, GPT-2 keeps the pronoun of its own story in {((patched > 0) == (own > 0)).float().mean():.0%} of the pairs.")
print(f"The PCD follows the full stop in {((pcd_donor > 0) == ~female).float().mean():.0%}.")
gap = (patched - donor).abs().mean()
print(f"Same full stop, two stories: GPT-2's log-odds differ by {gap:.2f}. Any decoder that reads only the full stop misses one of them by at least {gap / 2:.2f}.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">one pair: Last week Ben suffered a painful accident at the office. | Last week Victoria suffered a painful accident at the office. | same gender: Last week Brian suffered a painful accident at the office. 

story   full stop     GPT-2     PCD
she     she            3.50    3.12
she     he             2.08   -3.14
he      he            -3.64   -3.09
he      she           -1.60    2.98

After the swap, GPT-2 keeps the pronoun of its own story in 97% of the pairs.
The PCD follows the full stop in 98%.
Same full stop, two stories: GPT-2's log-odds differ by 5.49. Any decoder that reads only the full stop misses one of them by at least 2.74.</pre>

</details>

Look at the second and the fourth row. The PCD follows the full stop, as it must. GPT-2 follows the story. Its log-odds go about a quarter of the way to the other story (from 3.50 to 2.08, and from -3.64 to -1.60), but they keep their sign.

So the "suppose" was true, and the limit from question 3 is a real one. The two texts give a decoder the same full stop, and GPT-2's answers to them are far apart. No amount of training on the full stop alone can get both right.

## Readable, and used

Now we do the same swap for every place and every layer. We draw it next to something you already know how to measure: how well a linear readout can tell from that place whether the subject is female.

- **Read** (left): the balanced accuracy of your `readout_accuracy`, on the mean activation over the tokens of that place. The readout is fitted on 2,000 other stories and tested on subjects it has never seen.
- **Used** (right): how far GPT-2 moves towards the *other* story's answer when we swap that place. 0 means it doesn't move. 1 means that it answers exactly like the other story.

The first column is fixed by construction. At layer 0 the two stories differ only at the subject. Swapping the subject there gives exactly the other story ("used" is 1), and swapping any other place changes nothing (0). Nothing forces the later columns.

**Make a prediction first:** will the two maps look alike? Take the row of the full stop, and sketch both maps for it from layer 0 to layer 11.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MAP_PLACES = ["subject", "after the subject", "full stop", "continuation", "last token"]


@t.no_grad()
def place_activations(stories: list[str], before: list[str]) -> Float[Tensor, "n n_layers n_places d_model"]:
    """Mean residual stream over the tokens of each place, before every block."""
    chunks = []
    for start in range(0, len(stories), 250):
        batch = stories[start : start + 250]
        tokens = gpt2.to_tokens([s + SWAP_CONTINUATION for s in batch])
        where = dict(stop=n_real(gpt2.to_tokens(batch)), last=n_real(tokens), subject=t.tensor([gpt2.to_tokens(b).shape[1] for b in before[start : start + 250]], device=device))
        weights = t.stack([place_mask(p, seq_len=tokens.shape[1], **where).float() for p in MAP_PLACES], dim=1)
        weights = weights / weights.sum(-1, keepdim=True)
        stored = [None] * gpt2.cfg.n_layers

        def store_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> None:
            stored[hook.layer()] = (weights @ resid).cpu()

        with gpt2.hooks(fwd_hooks=[(f"blocks.{layer}.hook_resid_pre", store_hook) for layer in range(gpt2.cfg.n_layers)]):
            gpt2(tokens, stop_at_layer=gpt2.cfg.n_layers)
        chunks.append(t.stack(stored, dim=1))
    return t.cat(chunks)


train_pairs = utils.make_story_pairs(gpt2.tokenizer, "train", 1000, seed=1)
both = lambda frame: (frame.story.tolist() + frame.donor.tolist(), frame.before.tolist() * 2, t.tensor(frame.female.tolist() + (~frame.female).tolist()).float())
fit_stories, fit_before, fit_labels = both(train_pairs)
new_stories, new_before, new_labels = both(pairs)
fit_acts, new_acts = place_activations(fit_stories, fit_before), place_activations(new_stories, new_before)

n_layers = gpt2.cfg.n_layers
read, used, used_same = (t.zeros(len(MAP_PLACES), n_layers) for _ in range(3))
towards_other = female.float() * -2 + 1  # +1 if the other story is female, -1 if it is male
full_switch = (towards_other * (donor - own)).mean()
for p, place in enumerate(tqdm(MAP_PLACES, leave=False)):
    mask = place_mask(place, stop, last, own_tokens.shape[1], subject)
    for layer in range(n_layers):
        read[p, layer] = readout_accuracy(fit_acts[:, layer, p], fit_labels, new_acts[:, layer, p], new_labels)
        for source, result in [(donor_tokens, used), (same_tokens, used_same)]:
            swapped = she_or_he(swap_activations(gpt2, own_tokens, source, mask, layer))
            result[p, layer] = (towards_other * (swapped - own)).mean() / full_switch
utils.plot_read_and_used(read.numpy(), used.numpy(), MAP_PLACES, READ_LAYER, "Is the subject she or he? What you can read, and what GPT-2 uses")
print(f"Control: swapping in another subject of the SAME gender moves GPT-2 by at most {used_same.abs().max():.2f} of the full switch on average, at any place and layer.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/gpt2_read_and_used.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (text)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Control: swapping in another subject of the SAME gender moves GPT-2 by at most 0.01 of the full switch on average, at any place and layer.</pre>

</details>

Follow the dark boxes on the right from left to right. What is GPT-2 doing? And what did the PCD (red box) get wrong?

<details>
<summary>Answer</summary>

**On the right, the fact moves.** In the first layers GPT-2 uses only the subject's own token. From layer 5 on, a part has moved to the tokens after it. At layer 10 it is spread over the whole text, and at layer 11 most of what matters is at the
last token, where the next word is written. Add up any column: you get roughly 1 (1.16 at layer 10). So at layer 10 GPT-2 has several copies of `she`, and its last two blocks collect from all of them. Swap one, and the others still vote. The fact is passed on, and each column shows who holds it at that moment.

**On the left, the fact is everywhere.** After a single block, you can read it from any place. Look at the full stop at layer 3: a readout tells her from him with 0.98, and swapping it does nothing at all (0.00). And the subject's own token still says `she`
at layer 11, with an accuracy of 1.00, when GPT-2 has nearly stopped using it (0.07). Easy to read doesn't mean used.

(The readout has an easy job here. Its training stories use the same events and places as the test stories, and only the subject words are new. With new events and places too, as in section 3️⃣, the dense probe got 0.93 at the red box.)

**The red box** is what our PCD reads. The fact is there, with 0.99, and that is why the PCD predicts so well. But only 0.24 of GPT-2's decision goes through it. The PCD found *a* copy of the fact and took it for *the* cause.

Is the swap at the full stop simply too small to matter? The same-gender swap also changes the activations, and it moves GPT-2 by at most 0.01 on average. So the 0.24 is real, but it is only a part. And with the effect vector, every *token* got a push of the same length, and the full stop still
came out as a small part. Two different edits agree.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - edit your own story

Pick a story, a concept and a place, and compare what GPT-2 does with what the PCD predicts. Some things to try:

- Change `place` to `"full stop"`, `"last token"` or `"all but the full stop"`. When does GPT-2's top answer switch?
- *Add* a concept instead of removing it: `edit = lambda a: a + c["v"]`, on a story about kings. Can you make GPT-2 say `she`?
- Edit the full stop with twice the vector, then with five times. Can one token carry the whole effect if you push hard enough? What do the other questions do then?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

story, c, place = "The nurse lost her keys at the station.", concepts[0], "everywhere"  # concepts[0] is `she`
edit = lambda a: a - c["v"]

story_act, before = get_acts_and_behaviour([story])
after = behaviour_under_edit(gpt2, [story], edit, place)
with t.no_grad():
    pcd_before, pcd_after = (gpt2_pcd((a - act_mean) / act_scale).log_softmax(-1) for a in (story_act, edit(story_act)))
print(f"{story}   (removing {c['name']}: {place})\n")
for question in PRONOUNS:
    print(f"{PROBES[question]!r}")
    print(f"  GPT-2 before: {top_answers(before[0, question])}\n  GPT-2 after:  {top_answers(after[0, question])}")
    print(f"  PCD before:   {top_answers(pcd_before[0, question])}\n  PCD after:    {top_answers(pcd_after[0, question])}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">The nurse lost her keys at the station.   (removing #3 (she): everywhere)

' After that,'
  GPT-2 before: ' she' (0.49), '&lt;other&gt;' (0.18), ' the' (0.11)
  GPT-2 after:  '&lt;other&gt;' (0.23), ' he' (0.21), ' they' (0.14)
  PCD before:   ' she' (0.50), '&lt;other&gt;' (0.21), ' the' (0.09)
  PCD after:    '&lt;other&gt;' (0.24), ' the' (0.23), ' he' (0.19)
' That made'
  GPT-2 before: ' her' (0.46), ' it' (0.15), '&lt;other&gt;' (0.13)
  GPT-2 after:  ' him' (0.18), ' it' (0.17), '&lt;other&gt;' (0.17)
  PCD before:   ' her' (0.56), '&lt;other&gt;' (0.15), ' it' (0.10)
  PCD after:    ' him' (0.19), '&lt;other&gt;' (0.18), ' it' (0.13)</pre>

</details>

<details>
<summary>What do you see?</summary>

With `"everywhere"`, `she` disappears from the top answers, and `he` and `him` take its place. The PCD says nearly the same. Now switch to `"full stop"`: the PCD's prediction doesn't change at all. What about GPT-2's?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

Each claim of this part rests on one experiment. Cover the right-hand columns, and see whether you can fill them in yourself.

| We claim | Because | It would have been wrong if |
|---|---|---|
| Subtracting the effect vector *everywhere* takes the concept out of GPT-2's answers. | The log-odds of its pronoun fall by 2.8 to 5.4. With random vectors they change by about 0.5 at most. | the random vectors had done as much. |
| At the full stop alone, the PCD predicts far too much. | Slope 0.15 there. The same picture for two more PCDs. | the middle cloud had stayed on the diagonal. |
| The rest of the effect comes from tokens the PCD doesn't see. | The edit at all other tokens, where the PCD predicts zero. In log-odds, the four places nearly add up. | the right panel had stayed inside the grey band. |
| No decoder that reads only the full stop can fix this. | Same full stop, two stories, two different answers. | GPT-2 had followed the swapped full stop. |
| Easy to read doesn't mean used. | The two maps, with a same-gender swap as control. | the maps had looked alike. |

The slope of 0.92 isn't in this table. It compares a forecast for one token with an edit at sixteen, so it supports no claim about the PCD.

In one sentence: the PCD names the right concept, but what it reads at the full stop carries only a small part of what GPT-2 uses. That doesn't make it a bad tool. It tells you, in a few readable concepts, what GPT-2 knows about a story and what it will say. What it can't tell you is *which* activation GPT-2 uses. For that you have to change something and look.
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
You've built a PCD, watched an SAE chase loud features, trained both on GPT-2, and tested whether the PCD's concepts are
causally right. We ran five more experiments, each changing one thing, and we haven't shown you any of them. Before
you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental
   model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other. The score is
for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

## Q1. Fewer slots &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In the planted world, a PCD with $k = 4$ reached a held-out KL of 0.0076 nats (the marginal
baseline is 0.468). Each of the 6 concepts is on with probability 0.25, so an example has 1.5 active on average.

**This question changes.** You train the same PCD with $k = 2$.

```diff
- pcd = PCD(D_MODEL, N_LATENTS, K, N_QUESTIONS, N_ANSWERS)          # K = 4
+ pcd = PCD(D_MODEL, N_LATENTS, 2, N_QUESTIONS, N_ANSWERS)
```

The held-out KL is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.03 | 0.03 to 0.1 | 0.1 to 0.25 | 0.25 or more |

## Q2. Loud features as loud as the concepts &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** With loud features of size 2 to 4, the SAE put 0.03 of its encoder energy in the concept subspace;
with loud features of size 0.3 to 0.6 (Try it), 0.58.

In both runs there are 6 concepts, each present in a quarter of the examples, and 8 loud features, each present in half of them. The SAE has 12 latents, and 4 of them can be active at once.

**This question changes.** The loud features have size 1.0 to 1.5, about the size of a concept.

```diff
- sample_planted(world, 20_000, seed=1, loud_scale=(0.3, 0.6), p_concept=0.25)
+ sample_planted(world, 20_000, seed=1, loud_scale=(1.0, 1.5), p_concept=0.25)
```

The SAE's energy in the concept subspace is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.2 | 0.2 to 0.35 | 0.35 to 0.5 | 0.5 or more |

## Q3. Read another token &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Your PCD reads the full stop at layer 10. When we removed its `she` vector at that token only, the log-odds of GPT-2's pronoun changed by only 0.17 times what the PCD predicted.

**This question changes.** Train a new PCD of the same size on the activation at the **last token** of `" After that,"`, still at layer 10, with that one question. Then remove *its* `she` vector at that last token only.

```diff
- acts = last_token_logprobs_and_acts(gpt2, stories, " After that,", 10)[1]                         # at the full stop
+ acts = last_token_logprobs_and_acts(gpt2, [s + " After that," for s in stories], "", 10)[1]       # at the comma
```

The change in GPT-2's log-odds, divided by the change that this new PCD predicts, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.15 | 0.15 to 0.3 | 0.3 to 0.6 | 0.6 or more |

## Q4. Half an edit &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** On 150 test stories where the `she` latent was on, removing its effect vector everywhere changed GPT-2's answers by a mean KL of 0.323 nats over the five questions.

**This question changes.** You subtract only half of the vector.

```diff
- edit = lambda a: a - v            # everywhere
+ edit = lambda a: a - 0.5 * v      # everywhere
```

GPT-2's mean KL is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.03 | 0.03 to 0.1 | 0.1 to 0.2 | 0.2 to 0.3 | 0.3 or more |

## Q5. Remove a `she` that isn't there &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Removing the `she` vector everywhere, on the 150 stories where the latent was on, lowered the log-odds of `she` (against `he` and `they`) by 4.6, averaged over the two pronoun questions.

**This question changes.** The same edit, on 150 test stories with a **plural** subject where the `she` latent is **off**. There is no `she` to remove.

```diff
- stories = [s for s in test_stories if she_latent(s) > 0]
+ stories = [s for s in test_stories if plural(s) and she_latent(s) == 0]
```

The drop in the log-odds of `she` on these stories, divided by the drop in the lesson (4.6), is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.35 | 0.35 to 0.6 | 0.6 to 0.9 | 0.9 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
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
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("b", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=3),
        "Q4": Interval("b", points=3),
        "Q5": Interval("e", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal Q1</summary>

**Answer.** b, 0.023 nats.

With $k = 2$ the held-out KL is **0.023 nats**, three times that of the $k = 4$ PCD (0.0076), but still twenty times below the marginal baseline. An example has 1.5 active concepts on average, and only 16% of the examples have
three or more. On those, the error goes up most: from 0.011 to 0.054. On the other 84% it still more than doubles, from 0.007 to 0.017. So two slots don't simply "drop the third concept". The latents of the $k = 4$ PCD were mixtures, and two mixtures
can carry a part of three concepts.

If you chose d or e, you expected two slots to lose most of the behaviour. Count how often an example really needs more than two.
</details>

<details>
<summary>Reveal Q2</summary>

**Answer.** c, 0.27.

The SAE puts **0.27** of its encoder energy into the concept subspace: more than with loud features of size 2 to 4 (0.03), and much less than with quiet ones (0.58). The loud features are now about as large as a concept, but there are 8 of
them, each on in half of the examples. Each of the 6 concepts is on in only a quarter. Together the loud features still carry about three quarters of the variance (8 × 0.40 against 6 × 0.19). A good mental model asks "which directions carry
the most *variance*?", and not "which features are larger?".

If you chose d or e, you compared sizes and forgot how often each feature is on.
</details>

<details>
<summary>Reveal Q3</summary>

**Answer.** d, 0.44.

The new PCD predicts a change of -3.71, and GPT-2 changes by -1.62: a ratio of **0.44**. That's better than the 0.17 at the full stop, but still far from 1. Your map tells you why. At layer 10, swapping the last token moved GPT-2 by 0.37 of the full
switch, and swapping the full stop by 0.24. The rest comes from other tokens, which the last two blocks still read. A PCD at the last token doesn't see those either, so it overpromises too.

If you chose e, you may have thought: "the last token is where GPT-2 writes the answer, so everything is there". That's true after the last block, but not yet at layer 10. If you chose c, you expected the last token to be just another copy.
</details>

<details>
<summary>Reveal Q4</summary>

**Answer.** b, 0.054 nats.

Half of the vector gives **0.054 nats**, about a sixth of the whole vector's 0.323. If you guessed "half" (c), you treated KL as linear in the size of the edit. For small changes KL grows with the *square*, which gives about a quarter, 0.08. That is
b too. The log-odds behave more simply: the whole vector changes them by -4.56, and half of it by -1.97, a bit less than half.
</details>

<details>
<summary>Reveal Q5</summary>

**Answer.** e, 1.28.

On stories without a `she`, the same edit lowers the log-odds of `she` by **5.82**: *more* than on the stories where the latent was on (4.56). So we never really "removed a concept". Subtracting a vector is a **push** in a fixed direction. It pushes just as hard
when there is nothing to remove.

Why didn't we notice? The mean KL here is only 0.066, about a fifth of the lesson's 0.323. `she` was already unlikely after a story about kings, and making an unlikely word even less likely hardly changes the distribution. KL looks at the
probability that moved, and log-odds look at the push.

If you chose a, you took the word "remove" literally, as we did in section 4️⃣. To remove a concept only where it is, you need an edit that depends on the activation: for example, set its projection to a fixed value.
</details>

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key, and draws them. It trains two planted models and one GPT-2 PCD, and runs GPT-2 with three edits. That takes about a minute on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1": [0.01, 0.03, 0.1, 0.25],
    "Q2": [0.1, 0.2, 0.35, 0.5],
    "Q3": [0.05, 0.15, 0.3, 0.6],
    "Q4": [0.03, 0.1, 0.2, 0.3],
    "Q5": [0.1, 0.35, 0.6, 0.9],
}
q = {}

# Q1: two slots in the planted world, and where the error sits
t.manual_seed(0)
pcd_k2 = PCD(D_MODEL, N_LATENTS, 2, N_QUESTIONS, N_ANSWERS).to(device)
train_bottleneck(pcd_k2, pcd_loss, train_acts, train_behaviour)
story_kl = lambda model: (test_behaviour.exp() * (test_behaviour - model(test_acts).log_softmax(-1))).sum(-1).mean(-1).cpu()
with t.no_grad():
    kl_k2, kl_k4 = story_kl(pcd_k2), story_kl(pcd)
q["Q1"] = kl_k2.mean().item()
crowded = test_concepts.sum(-1) > 2
print(f"Q1 detail: at most two active concepts ({(~crowded).float().mean():.0%} of examples): KL {kl_k4[~crowded].mean():.3f} with k = 4, {kl_k2[~crowded].mean():.3f} with k = 2")
print(f"           three or more ({crowded.float().mean():.0%}): KL {kl_k4[crowded].mean():.3f} with k = 4, {kl_k2[crowded].mean():.3f} with k = 2")

# Q2: an SAE on loud features of size 1.0 to 1.5
q2_train, _, _ = sample_planted(world, 20_000, seed=1, loud_scale=(1.0, 1.5), p_concept=0.25)
q2_train = q2_train.to(device)
t.manual_seed(0)
sae_q2 = TopKSAE(D_MODEL, N_LATENTS, K).to(device)
train_bottleneck(sae_q2, sae_loss, q2_train)
with t.no_grad():
    q2_alive = (sae_q2.encode(q2_train) > 0).any(0)
q["Q2"] = subspace_energy(sae_q2.W_enc, world, q2_alive)[0]


# Q3: a PCD that reads the last token of " After that,"
def last_token_acts(stories: list[str]) -> Tensor:
    batches = [[s + SWAP_CONTINUATION for s in stories[i : i + 250]] for i in range(0, len(stories), 250)]
    return t.cat([last_token_logprobs_and_acts(gpt2, batch, "", READ_LAYER)[1] for batch in batches])


she, question = concepts[0], PROBES.index(SWAP_CONTINUATION)
she_odds = lambda logprobs: pronoun_log_odds(logprobs, "she")  # columns: after " After that,", after " That made"
last_train, last_test = last_token_acts(train_prompts), last_token_acts(test_prompts)
last_mean = last_train.mean(0)
last_scale = (last_train - last_mean).norm(dim=-1).mean() / d_gpt2**0.5
to_input = lambda raw: (raw - last_mean) / last_scale
t.manual_seed(0)
last_pcd = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, 1, N_GPT2_ANSWERS).to(device)
train_bottleneck(last_pcd, pcd_loss, to_input(last_train), gpt2_train_behaviour[:, [question]], **train_kwargs)
with t.no_grad():
    z_last_train, z_last_test = last_pcd.encode(to_input(last_train)), last_pcd.encode(to_input(last_test))
    j_last, _ = best_latent_auroc(z_last_train.cpu(), train_groups["she"], z_last_test.cpu(), test_groups["she"])
    v_last = concept_vector(last_train, z_last_train, j_last)
    rows_last = (z_last_test[:, j_last] > 0).nonzero().squeeze(-1)[:150]
    full_size = lambda raw: last_pcd(to_input(raw)).log_softmax(-1).expand(-1, N_PROBES, -1)  # same answer in every question slot
    predicted = (she_odds(full_size(last_test[rows_last] - v_last)) - she_odds(full_size(last_test[rows_last])))[:, 0].mean()
edited = behaviour_under_edit(gpt2, [test_prompts[i] for i in rows_last.tolist()], lambda a: a - v_last, "last token")
actual = (she_odds(edited) - she_odds(gpt2_test_behaviour[rows_last]))[:, 0].mean()
q["Q3"] = (actual / predicted).item()
print(f"Q3 detail: the new PCD predicts {predicted:.2f}, GPT-2 changes by {actual:.2f}")

# Q4: half the vector
half = behaviour_under_edit(gpt2, she["prompts"], lambda a: a - 0.5 * she["v"], "everywhere")
q["Q4"] = mean_kl(she["clean"], half)
print(f"Q4 detail: log-odds of she, half the vector {(she_odds(half) - she_odds(she['clean'])).mean():.2f}, the whole vector {she_odds(she['clean'] + she['changes']['everywhere']['vector']).mean() - she_odds(she['clean']).mean():.2f}")

# Q5: plural stories where the latent is off
she_off = (gpt2_z_test[:, she["latent"]] == 0).cpu() & (test_groups["they"] > 0)
q5_rows = she_off.nonzero().squeeze(-1)[:150].tolist()
q5_clean = gpt2_test_behaviour[q5_rows]
q5_edited = behaviour_under_edit(gpt2, [test_prompts[i] for i in q5_rows], lambda a: a - she["v"], "everywhere")
q5_drop = (she_odds(q5_edited) - she_odds(q5_clean)).mean()
lesson_drop = (she_odds(she["clean"] + she["changes"]["everywhere"]["vector"]) - she_odds(she["clean"])).mean()
q["Q5"] = (q5_drop / lesson_drop).item()
print(f"Q5 detail: {len(q5_rows)} stories, log-odds of she change by {q5_drop:.2f} (lesson: {lesson_drop:.2f}), mean KL {mean_kl(q5_clean, q5_edited):.3f}\n")

for name, value in q.items():
    print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
    assert letter(value, EDGES[name]) == quiz.questions[name].key, name
REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
    "Q1": [("k = 4", kl_k4.mean().item())],
    "Q2": [("loud 2-4", 0.03), ("loud 0.3-0.6", 0.58)],
    "Q3": [("full stop", 0.17)],
    "Q4": [("whole vector", mean_kl(she["clean"], she["clean"] + she["changes"]["everywhere"]["vector"]))],
    "Q5": [("lesson", 1.0)],
}
TITLES = {"Q1": "KL, k = 2", "Q2": "SAE energy on concepts", "Q3": "actual / predicted", "Q4": "KL, half the vector", "Q5": "drop / drop in the lesson"}
fig, axes = plt.subplots(1, 5, figsize=(17, 3.0), constrained_layout=True)
for ax, (name, value) in zip(axes, q.items()):
    edges = EDGES[name]
    right = max(edges[-1] * 1.4, value * 1.1, *[v * 1.1 for _, v in REFERENCE[name]])
    bounds = [0, *edges, right]
    for i, edge in enumerate(edges):
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for label, ref in REFERENCE[name]:
        ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlabel=TITLES[name], xlim=(0, right), ylim=(0, 1), yticks=[])
print("The written key matches these runs.")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/pcd_quiz_runs.png" width="1000">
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
## Teach the PCD about places

In section 4️⃣ the PCD promised much more for an edit at the full stop than GPT-2 delivered. Two changes to try, first one at a time and then together:

- **Read more tokens.** The paper's encoder reads 16 positions, each encoded separately, and the decoder sees all 16 soft tokens. Encode every token of the story and let the decoder see the sum. Does its prediction for an
  edit at the full stop get smaller, now that it can see the other copies?
- **Train on swaps.** Put the full stop of one training story into another, run GPT-2 to see what it says, and add these patched stories to the training set. What do you expect if the PCD still reads only the full stop? Use your
  answer to the no-code exercise. And what if it reads every token?

## Reading direction or effect vector?

We removed a concept with its effect vector. Try the encoder column $\hat w = W_{enc}[:, j] / \|W_{enc}[:, j]\|$ instead: set the projection $(a - b_{pre}) \cdot \hat w$ to its mean over stories where the latent is off.
(The PCD works in normalised units, so convert the edit to GPT-2's units first.) The PCD's own latent goes off, so the PCD predicts a large change. How much does GPT-2 change, even when you edit everywhere? What does that tell
you about using a detector as a steering direction?

## Dead concepts and the auxiliary loss

In the planted world, 2 of the PCD's 12 latents nearly died. Latents 0 and 5 have firing frequencies that round to 0.00 on the 4,000 test examples. All 12 GPT-2 latents fire on some test stories. With
larger dictionaries, TopK bottlenecks routinely end up with many **dead latents** that never make it into the top $k$, and so never receive gradient. The PCD paper uses an
auxiliary loss that, for the latents that have been inactive for a while, pushes their encoder directions towards activations on which they *nearly* fired:

$$
\mathcal{L}_{aux} = -\frac{\epsilon_{aux}}{k_{aux}} \sum_{i \in I} W_{enc,i} \cdot a
$$

where $I$ is the set of top-$k_{aux}$ dead latents by pre-activation. Train a GPT-2 PCD with $m = 128$, $k = 8$, count the dead latents, then implement the auxiliary loss and see
how many you can revive. Do the revived latents look interpretable on the dashboard?

## Add a question, get a concept

The PCD's weak `outdoors` readout suggests a test. Pair stories with the same subject, event and frame but different indoor and outdoor places. Compare how much GPT-2's answers change for each of the five questions and for two new continuations, `" They could hear the"` and `" Outside, the"`.

Choose a location-sensitive continuation on training stories. Re-extract the behaviour, retrain and redo the concept-accuracy plot on held-out stories. Does `outdoors` become easier to read? What happens to the other labels when $k$ stays at 3?

## Scale up the dictionary

We used 12 concepts so that the dashboard fits on a screen. Try $m \in \{32, 128\}$ and $k \in \{3, 8\}$. As $m$ grows, do the `she`/`he`/`they` concepts split into finer ones
(e.g. "she, and the event was good")? Does the best single-latent AUROC for each group go up or down? The paper found that concept interpretability improves with training data up
to a point and then plateaus, while SAEs with larger $k$ eventually overtake PCDs on auto-interp scores.

## An LLM decoder

The paper's decoder is an LLM reading soft tokens. You can build a miniature of this with GPT-2 itself as the decoder: insert the soft token $s = W_{emb}^\top z$ (now with
$d_{hidden} = 768$) as the embedding of a placeholder token in a prompt like `"<soft> After that,"`, and train only the encoder and $W_{emb}$ (keeping GPT-2 frozen) to make the
decoder's next-token distribution match the subject's. This is a cross between a PCD and a Patchscope ([7.1]). Does the frozen GPT-2 decoder learn to read concept embeddings at
all? If you've done [7.3] Mini Activation Oracles, compare with an oracle that reads the full activation.

## What this lesson doesn't show

- **One layer and one kind of story.** The PCD reads layer 10, at the full stop of templated stories. The maps show how much the answer depends on the layer.
- **Pronouns only.** We followed `she`, `he` and `they`. Sentiment may behave differently: Tigges et al. (below) find that GPT-2 uses punctuation tokens as summaries of sentiment. You have all the tools to test it.
- **Swaps and effect vectors are two kinds of edit, and neither is perfect.** An effect vector is one average direction for all stories. A swap at one token creates a mixture of two stories, which GPT-2 has never seen either.
- **Twelve concepts.** The paper's encoders have tens of thousands of concepts and an LLM as decoder. Ours has 12 and a small MLP. That makes the dashboard readable. Some of our concepts would split in a larger dictionary. The argument
  about one input and two answers doesn't depend on the size.
- **Only five questions.** The dense probe reads `outdoors` at 0.87 and the PCD code at 0.54. Other questions might change that.
- **The planted world's contrast is designed.** The SAE's failure there depends on the loud features carrying more variance than the concepts. On GPT-2 the gap between PCD and SAE is small.

## Further reading

- Huang, Choi, Johnson, Schwettmann & Steinhardt (2025), [*Predictive Concept Decoders: Training Scalable End-to-End Interpretability Assistants*](https://arxiv.org/abs/2512.15712). The method this section is based on. Includes pretraining on FineWeb, finetuning on user-attribute questions, and applications to jailbreak detection, secret hints and implanted concepts.
- Koh et al. (2020), [*Concept Bottleneck Models*](https://arxiv.org/abs/2007.04612). The original concept bottleneck: predict human-labelled concepts first, then the label from the concepts. PCDs replace the human labels with a sparsity constraint and a behavioural target.
- Pan et al. (2024), [*LatentQA: Teaching LLMs to Decode Activations Into Natural Language*](https://arxiv.org/abs/2412.08686). The no-bottleneck version of the decoder, and the main baseline in the PCD paper. See also [1.3.4] and [7.3] on Activation Oracles.
- Braun, Taylor, Goldowsky-Dill & Sharkey (2024), [*Identifying Functionally Important Features with End-to-End Sparse Dictionary Learning*](https://arxiv.org/abs/2405.12241). SAEs trained to preserve the model's output distribution rather than the activation: the same "predictive vs reconstructive" argument as section 2️⃣, applied to SAEs.
- Gao et al. (2024), [*Scaling and evaluating sparse autoencoders*](https://arxiv.org/abs/2406.04093). TopK SAEs, and the dead-latent auxiliary loss that the PCD paper adapts.
- Ravichander, Belinkov & Hovy (2021), [*Probing the Probing Paradigm: Does Probing Accuracy Entail Task Relevance?*](https://arxiv.org/abs/2005.00719), and Elazar, Ravfogel, Jacovi & Goldberg (2021), [*Amnesic Probing*](https://arxiv.org/abs/2006.00995). Two earlier papers on your left and right maps: a property can be easy to read from a model that doesn't need it.
- Meng, Bau, Andonian & Belinkov (2022), [*Locating and Editing Factual Associations in GPT*](https://arxiv.org/abs/2202.05262). Causal tracing, the layer-by-token map for facts in much larger GPT models. There too, information moves from the subject to the last token.
- Hewitt & Liang (2019), [*Designing and Interpreting Probes with Control Tasks*](https://arxiv.org/abs/1909.03368). Why probe accuracy needs controls, and the idea of selectivity.
- Marks & Tegmark (2023), [*The Geometry of Truth*](https://arxiv.org/abs/2310.06824). Mean-difference directions are more causally implicated than logistic-regression probes, which is why we use effect vectors in section 4️⃣.
- Makelov, Lange & Nanda (2023), [*Is This the Subspace You Are Looking For?*](https://arxiv.org/abs/2311.17030). An interpretability illusion for subspace interventions: an edit can change behaviour through a dormant pathway, so "the edit changed behaviour" does not by itself mean "the concept lives here".
- Tigges, Hollinsworth, Geiger & Nanda (2023), [*Linear Representations of Sentiment in Large Language Models*](https://arxiv.org/abs/2310.15154). Evidence that sentiment is summarised at punctuation tokens, and that later tokens read it there. Compare with what you found for pronouns.
'''
