# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "Replace the exact MLP",
        "icon": "1-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Recover signed paths",
        "icon": "2-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Challenge the graph",
        "icon": "3-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Train a transcoder on GPT-2",
        "icon": "4-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Virtual weights",
        "icon": "5-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Held-out Quiz",
        "icon": "bullseye",
        "subtitle": ""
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
# [6.4] Transcoders and Attribution Graphs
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
Why does a model call a red square "warm"? In a toy model we can build by hand, one decision has a target score of
**1.60**, and exactly three features explain it: `red` adds 0.20, `square` adds 0.15, and a feature that fires only for
*red and square* adds 1.25. Two of that conjunction feature's three input paths are positive (+2.50 each) and one is
negative (-3.75), so the signs matter. We'll recover that graph from the weights, then break it with controls. The toy
is a hand-built stand-in, so every edge can be checked against ground truth.

Then we do it on a real model. A **transcoder** is a sparse dictionary that reads an MLP's *input* and predicts its
*output*, so its features replace the whole MLP rather than describing its output after the fact. Train an SAE and a
transcoder on GPT-2 Small's layer-8 MLP at the same sparsity (32 active features per token), and splice each back into
the model. The SAE recovers **57.9%** of the model's loss, the transcoder **41.2%**, and a transcoder with
a linear skip connection **52.2%**. 0% means the MLP's output is replaced by its average, and 100% means the
model is untouched.

**In this section you will:**

- replace an MLP with sparse features and read its exact attribution graph on a toy;
- test the graph with interventions against random, shuffled and reconstruction-only controls;
- train a transcoder and a skip transcoder on GPT-2 and compare them with an SAE trained on the same MLP, at matched
  sparsity;
- compute input-independent feature-to-feature weights between two transcoder layers, and check them against
  interventions on real text.

**Prerequisites:** [6.1] SAE Variants.

The workflow for tracing a circuit with *released* transcoders on a real model is in [1.4.2] SAE Circuits, Parts 2 to
4. It
is worth doing first if you haven't: this lesson builds the part that lesson doesn't, which is training a transcoder and
comparing it with an SAE.

**Setup:** Parts 1 to 3 run anywhere in seconds. Parts 4 and 5 need a CUDA GPU with about 12 GB free: they train six
small dictionaries on GPT-2 Small and take about 7 minutes in total on a laptop GPU, plus a one-off download of the
released layer-7 and layer-8 transcoders.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Replace the exact MLP

A small MLP that decides whether a coloured shape looks "warm" or "cool", and a transcoder that replaces it exactly.
You build the encoder, the decoder and the full replacement, and check it against the MLP's own output.

> ##### Learning Objectives
>
> - Implement a transcoder's encoder, decoder and forward pass
> - Understand why a transcoder reads the MLP's input and writes its output
> - Decompose a reconstruction into one vector per feature

### 2️⃣ Recover signed paths

For one input the ReLU gates are fixed, so the model is linear and every path from an input to a feature to the score
has an exact signed contribution. You compute them and extract the attribution graph.

> ##### Learning Objectives
>
> - Compute signed input-to-feature and feature-to-score contributions
> - Extract a sparse attribution graph that keeps inhibitory edges
> - Explain why the encoder bias is part of the graph

### 3️⃣ Challenge the graph

A graph is a claim, so you test it. You rerun the decoder after keeping or removing the graph's features, and compare
with a random set, shuffled features, a graph with shuffled edges, and a ranking that ignores the behaviour.

> ##### Learning Objectives
>
> - Implement an edge-conservation check and an intervention-based faithfulness score
> - Compare a graph's faithfulness with three matched controls
> - Change the input and predict how the graph changes

### 4️⃣ Train a transcoder on GPT-2

Three dictionaries of width 6,144 on GPT-2 Small's layer-8 MLP: an SAE on the MLP's output, a transcoder, and a skip
transcoder. You build the transcoder, its loss and the splice that measures how much of the model's loss survives, then
plot loss recovered against sparsity.

> ##### Learning Objectives
>
> - Implement a transcoder with an optional linear skip connection
> - Implement the loss and the loss-recovered splice for an MLP replacement
> - Compare an SAE, a transcoder and a skip transcoder at matched L0

### 5️⃣ Virtual weights

Between two transcoder layers, the weight from an earlier feature to a later one doesn't depend on the input. You
compute it for two released GPT-2 transcoders and check it against interventions on 20 prompts.

> ##### Learning Objectives
>
> - Implement virtual weights between the features of two layers
> - Measure whether the input-independent weight predicts the effect of ablating a feature
> - Compare against a control with shuffled decoder rows

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how a graph, a sparsity level, a layer and a skip connection change faithfulness and loss recovered
> - Predict how much of a skip transcoder's output the skip path carries

### ☆ Bonus

Hunt a missing edge, trace a published circuit through released transcoders, and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from __future__ import annotations

MAIN = __name__ == "__main__"

import sys
import time
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

import torch as t
import torch.nn as nn
import torch.nn.functional as F

if MAIN:
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import display
    from tqdm.auto import tqdm

chapter = "chapter6_sparse_feature_methods"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
section_dir = root_dir / chapter / "exercises" / "part4_transcoders"
for path in [root_dir, root_dir / chapter / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

import part1_sae_variants.utils as sae_utils
import part4_transcoders.tests as tests
import part4_transcoders.utils as utils
from part1_sae_variants.solutions import Spliced, batchtopk_encode
from part4_transcoders.utils import TranscoderStep

Activations = namedtuple("Activations", ["x", "y"])  # an MLP's input (after ln2) and output, one row per token

if MAIN:
    device = "cuda" if t.cuda.is_available() else "cpu"
    assets_dir = section_dir / "media"
    assets_dir.mkdir(exist_ok=True)
    print(f"torch={t.__version__} | device={device}")
    if device == "cpu":
        print("No CUDA GPU found: Parts 1 to 3 run on the CPU, and Parts 4 and 5 are skipped.")
    RUN_GPT2 = device == "cuda"

GPT2_REVISION = sae_utils.GPT2_REVISION
RELEASED_TRANSCODERS = ("jacobdunefsky/gpt2small-transcoders", "8f254a3a8cda641cb078137415b6b9503e10fc6b")


@dataclass(frozen=True)
class ToyOrganism:
    input_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    output_names: tuple[str, ...]
    encoder_weight: t.Tensor
    encoder_bias: t.Tensor
    decoder_weight: t.Tensor
    decoder_bias: t.Tensor
    readout: t.Tensor


@dataclass(frozen=True)
class TranscoderOutput:
    pre_acts: t.Tensor
    feature_acts: t.Tensor
    reconstructed_activations: t.Tensor


@dataclass(frozen=True)
class ReconstructionDecomposition:
    feature_components: t.Tensor
    bias_component: t.Tensor
    reconstructed_activations: t.Tensor


@dataclass(frozen=True)
class EdgeAttributions:
    input_to_feature: t.Tensor
    feature_to_score: t.Tensor
    downstream_effects: t.Tensor


@dataclass(frozen=True)
class AttributionEdge:
    source_type: str
    source_id: int
    target_type: str
    target_id: int
    weight: float


@dataclass(frozen=True)
class AttributionGraph:
    feature_ids: tuple[int, ...]
    edges: tuple[AttributionEdge, ...]


@dataclass(frozen=True)
class CausalValidation:
    clean_score: float
    zero_score: float
    retained_score: float
    ablated_score: float
    faithfulness: float
    normalized_damage: float

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Replace the exact MLP
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A small MLP we can read by hand

The toy sees four binary inputs: `red`, `blue`, `square`, `circle`. Its MLP has six hidden units, and a readout turns
the
three-dimensional output into one score, `warm_square - cool_circle`. We chose the weights so each hidden unit is
something you can name: four detectors for the four basic inputs, plus two conjunctions, `red AND square` and
`blue AND circle`. A transcoder would have to *find* such units. Here we give it the answer, so that every later claim
can be checked against it.

**What a transcoder is, in one picture.** An MLP turns its input into an output through hidden "neurons" that are
usually a mix of many ideas. A transcoder is a wider layer that is trained to do the same job with units that fire
rarely, so each unit can have a name:

```
MLP input x  -->  [ encoder + ReLU ]  -->  sparse features f  -->  [ decoder ]  -->  MLP output y
                   only a few of the features are nonzero for any one input
```

An SAE reads and rewrites the *same* activation. A transcoder reads the MLP's input and writes its output, so the
features stand in for the MLP's whole computation, and we can follow them through the model. The equations are

$$z = W_{enc}x + b_{enc}, \qquad f = \operatorname{ReLU}(z), \qquad y = W_{dec}f + b_{dec}.$$

`W_enc` is stored as `(features, d_in)` and `W_dec` as `(features, d_out)`. Sparse-dictionary background is in
[6.1]; transcoders on a real model are in [1.4.2] Part 2.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_toy_organism() -> ToyOrganism:
    """The coloured-shape MLP, written as the transcoder that replaces it exactly."""
    encoder_weight = t.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # red
            [0.0, 1.0, 0.0, 0.0],  # blue
            [0.0, 0.0, 1.0, 0.0],  # square
            [0.0, 0.0, 0.0, 1.0],  # circle
            [1.0, 0.0, 1.0, 0.0],  # red AND square
            [0.0, 1.0, 0.0, 1.0],  # blue AND circle
        ]
    )
    encoder_bias = t.tensor([-0.5, -0.5, -0.5, -0.5, -1.5, -1.5])
    decoder_weight = t.tensor(
        [
            [0.4, 0.0, 0.2],
            [0.0, 0.4, 3.0],
            [0.3, 0.0, 0.0],
            [0.0, 0.3, 2.5],
            [2.0, -0.5, 0.0],
            [-0.5, 2.0, 3.0],
        ]
    )
    return ToyOrganism(
        input_names=("red", "blue", "square", "circle"),
        feature_names=("red", "blue", "square", "circle", "red_square", "blue_circle"),
        output_names=("warm_square", "cool_circle", "style"),
        encoder_weight=encoder_weight,
        encoder_bias=encoder_bias,
        decoder_weight=decoder_weight,
        decoder_bias=t.zeros(3),
        readout=t.tensor([1.0, -1.0, 0.0]),
    )


def make_toy_input(color: str, shape: str) -> t.Tensor:
    """Encode one of the four valid coloured shapes as a binary vector."""
    if color not in {"red", "blue"}:
        raise ValueError("color must be 'red' or 'blue'.")
    if shape not in {"square", "circle"}:
        raise ValueError("shape must be 'square' or 'circle'.")
    return t.tensor([float(color == "red"), float(color == "blue"), float(shape == "square"), float(shape == "circle")])


if MAIN:
    organism = make_toy_organism()
    inputs = make_toy_input("red", "square")
    print("input:", dict(zip(organism.input_names, inputs.tolist())))
    print("readout (warm_square - cool_circle):", organism.readout.tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `encode`, `decode` and `transcoder_forward`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement the replacement path. `encode` returns the pre-activations (so we can see which ReLU gates are open) and the
feature activations. `decode` maps feature activations to the MLP's output space. `transcoder_forward` chains them and
returns a `TranscoderOutput`. Weights are stored as in the equations above: `encoder_weight` is `(features, d_in)`
and `decoder_weight` is `(features, d_out)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def encode(
    inputs: t.Tensor,
    encoder_weight: t.Tensor,
    encoder_bias: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Map MLP inputs to pre-activations and sparse ReLU feature activations."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if inputs.shape[-1] != encoder_weight.shape[-1]:
        raise ValueError("inputs last dimension must match encoder input dimension.")
    if encoder_weight.shape[0] != encoder_bias.shape[0]:
        raise ValueError("encoder feature dimension must match encoder_bias.")
    pre_acts = inputs.float() @ encoder_weight.float().T + encoder_bias.float()
    return pre_acts, F.relu(pre_acts)
    # END SOLUTION


def decode(
    feature_acts: t.Tensor,
    decoder_weight: t.Tensor,
    decoder_bias: t.Tensor,
) -> t.Tensor:
    """Map sparse feature activations into the replaced MLP's output space."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if feature_acts.shape[-1] != decoder_weight.shape[0]:
        raise ValueError("feature dimension must match decoder rows.")
    if decoder_weight.shape[1] != decoder_bias.shape[0]:
        raise ValueError("decoder output dimension must match decoder_bias.")
    return feature_acts.float() @ decoder_weight.float() + decoder_bias.float()
    # END SOLUTION


def transcoder_forward(
    inputs: t.Tensor,
    encoder_weight: t.Tensor,
    decoder_weight: t.Tensor,
    *,
    encoder_bias: t.Tensor | None = None,
    decoder_bias: t.Tensor | None = None,
) -> TranscoderOutput:
    """Run the encoder and decoder that replace one MLP computation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    encoder_bias = (
        t.zeros(encoder_weight.shape[0], device=inputs.device)
        if encoder_bias is None
        else encoder_bias.to(inputs.device)
    )
    decoder_bias = (
        t.zeros(decoder_weight.shape[1], device=inputs.device)
        if decoder_bias is None
        else decoder_bias.to(inputs.device)
    )
    pre_acts, feature_acts = encode(inputs, encoder_weight, encoder_bias)
    reconstructed = decode(feature_acts, decoder_weight, decoder_bias)
    return TranscoderOutput(pre_acts, feature_acts, reconstructed)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_encoder_decoder_and_forward_recover_exact_mlp(encode, decode, transcoder_forward)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`inputs @ encoder_weight.T` gives one number per feature. The decoder's rows already are one vector per feature, so
`feature_acts @ decoder_weight` needs no transpose. The pre-activations are returned before the ReLU.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** for a red square, how many of the six features are nonzero, and which? Which feature is
the only one that needs *both* the red and the square input?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    output = transcoder_forward(
        inputs,
        organism.encoder_weight,
        organism.decoder_weight,
        encoder_bias=organism.encoder_bias,
        decoder_bias=organism.decoder_bias,
    )
    print("pre-activations :", output.pre_acts.tolist())
    print("feature acts    :", output.feature_acts.tolist())
    print("reconstruction  :", [round(v, 2) for v in output.reconstructed_activations.tolist()])
    print("score           :", round(float(output.reconstructed_activations @ organism.readout), 2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Three features fire: `red`, `square` and `red_square`, each at 0.5. `red_square` needs both inputs: its pre-activation
is
1 + 1 - 1.5 = 0.5 (the encoder bias is -1.5), whereas a red circle would give 1 + 0 - 1.5 < 0 and the ReLU would close.
The reconstruction `[1.35, -0.25, 0.10]` is exactly what the MLP outputs, so the score is 1.35 + 0.25 = 1.60.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Next, a helper rather than an exercise: it keeps one output vector per feature, so we can see each feature's share of
the reconstruction. The vectors plus the decoder bias add up to the reconstruction exactly.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def reconstruction_decomposition(
    feature_acts: t.Tensor,
    decoder_weight: t.Tensor,
    decoder_bias: t.Tensor,
) -> ReconstructionDecomposition:
    """Decompose a reconstruction into one vector per feature plus decoder bias."""

    if feature_acts.shape[-1] != decoder_weight.shape[0]:
        raise ValueError("feature dimension must match decoder rows.")
    feature_components = feature_acts.float().unsqueeze(-1) * decoder_weight.float()
    reconstructed = feature_components.sum(dim=-2) + decoder_bias.float()
    return ReconstructionDecomposition(feature_components, decoder_bias.float(), reconstructed)


if MAIN:
    decomposition = reconstruction_decomposition(output.feature_acts, organism.decoder_weight, organism.decoder_bias)
    for name, vector in zip(organism.feature_names, decomposition.feature_components):
        if vector.abs().sum() > 0:
            print(f"{name:11s} writes {[round(v, 3) for v in vector.tolist()]}")
    print("sum + bias =", [round(v, 3) for v in decomposition.reconstructed_activations.tolist()])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A transcoder is an encoder, a ReLU and a decoder. It reads the MLP's input and is trained to write the MLP's output.
- In the toy, it replaces the MLP exactly: three features fire for a red square, and their decoder vectors add up to
  `[1.35, -0.25, 0.10]`.
- Because the replacement is exact here, any disagreement later is a bug in our code, not a limit of the method.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Recover signed paths
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why a graph is exact here

For one fixed input, every ReLU gate is either open (the feature fires) or closed. With the gates fixed, the model is
a sum of straight lines, so the effect on the score of every path from an input to a feature to the score can be
written down exactly. **The trap:** the encoder bias is a source too. For `red_square` it contributes -3.75, which
cancels most of the two +2.50 input paths. Drop it and the graph claims the feature matters four times more than it
does.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `feature_edge_attributions`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Compute each source's signed contribution to the score through each feature. A source is one of the four inputs, or the
encoder bias as a fifth row. The effect of a feature on the score is `decoder_weight @ readout`, and a closed gate
contributes nothing.

For source $s$ and feature $j$, with gate $g_j = [z_j > 0]$ and downstream effect $d_j$ (row $j$ of `decoder_weight @
readout`):

$$A_{sj} = x_s \, W_{enc}[j, s] \, g_j \, d_j, \qquad A_{\text{bias},j} = b_{enc,j} \, g_j \, d_j.$$

Return the `(5, 6)` matrix `input_to_feature`, the per-feature `feature_to_score = feature_acts * d`, and `d`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def feature_edge_attributions(
    inputs: t.Tensor,
    pre_acts: t.Tensor,
    feature_acts: t.Tensor,
    encoder_weight: t.Tensor,
    encoder_bias: t.Tensor,
    decoder_weight: t.Tensor,
    readout: t.Tensor,
) -> EdgeAttributions:
    """Compute exact signed path attributions in the locally linear ReLU model."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if inputs.ndim != 1 or pre_acts.ndim != 1 or feature_acts.ndim != 1:
        raise ValueError("This local graph exercise expects one unbatched example.")
    if inputs.shape[0] != encoder_weight.shape[1]:
        raise ValueError("input dimension must match encoder columns.")
    if pre_acts.shape != feature_acts.shape or pre_acts.shape[0] != encoder_weight.shape[0]:
        raise ValueError("pre_acts and feature_acts must match the encoder feature dimension.")
    downstream_effects = decoder_weight.float() @ readout.float()
    gates = pre_acts.gt(0).float()
    input_terms = inputs.float().unsqueeze(-1) * encoder_weight.float().T
    bias_terms = encoder_bias.float().unsqueeze(0)
    local_terms = t.cat([input_terms, bias_terms], dim=0)
    input_to_feature = local_terms * gates.unsqueeze(0) * downstream_effects.unsqueeze(0)
    feature_to_score = feature_acts.float() * downstream_effects
    return EdgeAttributions(input_to_feature, feature_to_score, downstream_effects)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_feature_edge_attributions_are_exact_and_conserved(transcoder_forward, feature_edge_attributions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Compute `downstream_effects = decoder_weight @ readout` first. Stack `inputs[:, None] * encoder_weight.T` on top of
`encoder_bias[None, :]` to get the five sources, then multiply by the gates (`pre_acts > 0`) and by the downstream
effects. Forgetting the bias row breaks the check that the incoming paths of each feature add up to its
feature-to-score value.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** `red_square` has two input paths of +2.50 each. Is its net contribution to the score
bigger than 5, equal to 5, or smaller?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    attributions = feature_edge_attributions(
        inputs,
        output.pre_acts,
        output.feature_acts,
        organism.encoder_weight,
        organism.encoder_bias,
        organism.decoder_weight,
        organism.readout,
    )
    for j, name in enumerate(organism.feature_names):
        column = attributions.input_to_feature[:, j]
        if column.abs().sum() > 0:
            paths = ", ".join(f"{s}:{v:+.2f}" for s, v in zip((*organism.input_names, "bias"), column.tolist()) if v)
            print(f"{name:11s} paths [{paths}] -> contributes {attributions.feature_to_score[j]:+.2f} to the score")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Smaller: `red_square` contributes +1.25, not 5. Its two input paths add +5.00 and its bias path subtracts 3.75. If you
had looked only at the size of the edges, you'd have thought it was the biggest by a factor of four; with signs it is
still the biggest feature, but its inhibitory edge is the reason the number is 1.25. The three contributions
(0.20 + 0.15 + 1.25) add up to the score, 1.60.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `extract_attribution_graph`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Rank the features by the size of their feature-to-score contribution, keep the top `top_k_features`, and keep every
nonzero incoming edge of the kept features, with its sign. Each kept feature also gets a `feature -> score` edge. The
bias is the last row of `input_to_feature`, and its edges are tagged `source_type="bias"`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def extract_attribution_graph(
    input_to_feature: t.Tensor,
    feature_to_score: t.Tensor,
    *,
    top_k_features: int,
    min_abs_edge: float = 1e-8,
) -> AttributionGraph:
    """Keep the strongest feature nodes and every nonzero incoming signed edge."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if input_to_feature.ndim != 2:
        raise ValueError("input_to_feature must have shape (sources, features).")
    if input_to_feature.shape[1] != feature_to_score.shape[0]:
        raise ValueError("feature dimensions must match.")
    if top_k_features <= 0:
        raise ValueError("top_k_features must be positive.")
    ranked = sorted(
        range(feature_to_score.numel()),
        key=lambda feature_id: (-abs(float(feature_to_score[feature_id].item())), feature_id),
    )
    selected = tuple(
        feature_id for feature_id in ranked if abs(float(feature_to_score[feature_id].item())) > min_abs_edge
    )[:top_k_features]
    edges: list[AttributionEdge] = []
    bias_source = input_to_feature.shape[0] - 1
    for feature_id in selected:
        for source_id in range(input_to_feature.shape[0]):
            weight = float(input_to_feature[source_id, feature_id].item())
            if abs(weight) <= min_abs_edge:
                continue
            edges.append(
                AttributionEdge(
                    source_type="bias" if source_id == bias_source else "input",
                    source_id=0 if source_id == bias_source else source_id,
                    target_type="feature",
                    target_id=feature_id,
                    weight=weight,
                )
            )
        edges.append(AttributionEdge("feature", feature_id, "score", 0, float(feature_to_score[feature_id].item())))
    return AttributionGraph(feature_ids=selected, edges=tuple(edges))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_graph_extraction_recovers_known_ground_truth(extract_attribution_graph)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Sort feature ids by `-abs(feature_to_score[i])` and take the first `top_k_features` with a nonzero contribution. Then
loop over the sources and keep an edge when `abs(weight)` is above the threshold, *including* negative weights. Taking
the
top edges globally would leave a feature without its cancelling bias edge.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def plot_attribution_graph(
    organism: ToyOrganism,
    edge_attributions: EdgeAttributions,
    graph: AttributionGraph,
    *,
    save_path: Path | None = None,
):
    """Plot the exact signed edge heatmap and extracted graph."""

    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    matrix = edge_attributions.input_to_feature.detach().cpu()
    source_names = (*organism.input_names, "encoder bias")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    limit = float(matrix.abs().max().item())
    image = axes[0].imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axes[0].set_xticks(range(len(organism.feature_names)), organism.feature_names, rotation=35, ha="right")
    axes[0].set_yticks(range(len(source_names)), source_names)
    axes[0].set_title("Exact signed path attribution")
    axes[0].set_xlabel("target feature")
    axes[0].set_ylabel("source")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = float(matrix[row, col].item())
            if abs(value) > 1e-8:
                axes[0].text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=axes[0], shrink=0.78, label="contribution to score")

    ax = axes[1]
    ax.set_title("Recovered graph for red square")
    ax.set_xlim(-0.15, 2.2)
    ax.set_ylim(-0.7, 4.7)
    ax.axis("off")
    source_pos = {i: (0.0, 4.0 - i) for i in range(len(organism.input_names))}
    bias_pos = (0.0, -0.25)
    feature_pos = {feature_id: (1.05, 3.4 - rank * 1.4) for rank, feature_id in enumerate(graph.feature_ids)}
    target_pos = (2.05, 2.0)
    for source_id, position in source_pos.items():
        ax.scatter(*position, s=850, color="#d7e8f5", edgecolor="#234", zorder=3)
        ax.text(*position, organism.input_names[source_id], ha="center", va="center", fontsize=9, zorder=4)
    ax.scatter(*bias_pos, s=850, color="#ece7df", edgecolor="#543", zorder=3)
    ax.text(*bias_pos, "bias", ha="center", va="center", fontsize=9, zorder=4)
    for feature_id, position in feature_pos.items():
        ax.scatter(*position, s=1100, color="#f2d6a2", edgecolor="#543", zorder=3)
        ax.text(*position, organism.feature_names[feature_id], ha="center", va="center", fontsize=9, zorder=4)
    ax.scatter(*target_pos, s=1200, color="#d8ead2", edgecolor="#243", zorder=3)
    ax.text(*target_pos, "warm - cool", ha="center", va="center", fontsize=9, zorder=4)
    max_weight = max(abs(edge.weight) for edge in graph.edges)
    for edge in graph.edges:
        if edge.target_type == "feature":
            start = bias_pos if edge.source_type == "bias" else source_pos[edge.source_id]
            end = feature_pos[edge.target_id]
        else:
            start = feature_pos[edge.source_id]
            end = target_pos
        color = "#0b6e4f" if edge.weight > 0 else "#b42318"
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=0.8 + 3.0 * abs(edge.weight) / max_weight,
                color=color,
                alpha=0.85,
                shrinkA=22,
                shrinkB=25,
                connectionstyle="arc3,rad=0.04",
                zorder=2,
            )
        )
        if edge.target_type == "score":
            midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
            ax.text(*midpoint, f"{edge.weight:+.2f}", fontsize=7, color=color, ha="center", va="center")
    ax.text(0.0, 4.55, "inputs", ha="center", weight="bold")
    ax.text(1.05, 4.55, "active features", ha="center", weight="bold")
    ax.text(2.05, 4.55, "target", ha="center", weight="bold")
    ax.text(1.05, -0.55, "green: positive    red: inhibitory", ha="center", fontsize=8)
    fig.suptitle("Toy ground truth: every displayed edge is analytically exact", fontsize=14, weight="bold")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


if MAIN:
    graph = extract_attribution_graph(attributions.input_to_feature, attributions.feature_to_score, top_k_features=3)
    print("recovered features:", [organism.feature_names[i] for i in graph.feature_ids])
    print("recovered edges   :", len(graph.edges))
    fig = plot_attribution_graph(organism, attributions, graph)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_attribution_toy_ground_truth.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Left: the exact signed contribution of each source to each feature. Exactly seven cells are nonzero. Right: the same
paths as a graph, with green for positive and red for inhibitory edges. The red bias arrow into `red_square` is the
-3.75. The graph has three feature nodes and ten edges (seven into features, three into the score), as it should.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- With the ReLU gates fixed, each path from a source through a feature to the score has an exact signed contribution.
- The encoder bias is a source, and its negative edge is what makes `red_square` contribute 1.25 rather than 5.
- A sparse graph keeps the strongest features and *all* their signed incoming edges.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Challenge the graph
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two ways to check a graph

A graph is a claim: "these features and edges explain this decision". We check it two ways. **Conservation** is
bookkeeping: at every feature, the edges coming in must add up to the edge going out to the score. **Interventions** are
the real test: keep only the graph's features, rerun the decoder, and see whether the score survives, then remove them
and
see whether it collapses. For both we use controls that *should* fail, so that a pass means something.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `edge_conservation_score`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

For each feature, add up its incoming edge weights and compare with its `feature -> score` weight. Return
`1 - sum(|incoming - outgoing|) / sum(|outgoing|)`, floored at 0. An exact graph scores 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def edge_conservation_score(edges: tuple[AttributionEdge, ...] | list[AttributionEdge], n_features: int) -> float:
    """Measure whether incoming signed paths agree with each feature-to-score edge."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    incoming = t.zeros(n_features)
    outgoing = t.zeros(n_features)
    for edge in edges:
        if edge.target_type == "feature":
            incoming[edge.target_id] += edge.weight
        elif edge.source_type == "feature" and edge.target_type == "score":
            outgoing[edge.source_id] += edge.weight
    denominator = outgoing.abs().sum().item()
    if denominator == 0:
        return 1.0 if incoming.abs().sum().item() == 0 else 0.0
    score = 1.0 - (incoming - outgoing).abs().sum().item() / denominator
    return max(0.0, score)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_edge_conservation_score(edge_conservation_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Accumulate `incoming[target_id]` for edges whose `target_type` is `"feature"` and `outgoing[source_id]` for edges that
go
from a feature to the score, then compare the two vectors feature by feature. Comparing only the two totals would miss a
misplaced edge.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The control for conservation is a graph with the same ten edges and the same weights, but with every incoming edge moved
to the next feature. A helper builds it:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shuffle_input_edge_targets(
    edges: tuple[AttributionEdge, ...] | list[AttributionEdge],
    *,
    n_features: int,
    shift: int = 1,
) -> tuple[AttributionEdge, ...]:
    """Cyclically move incoming edges while leaving feature-to-score edges fixed."""

    if n_features <= 1:
        raise ValueError("n_features must be greater than one.")
    shift %= n_features
    return tuple(
        AttributionEdge(
            edge.source_type,
            edge.source_id,
            edge.target_type,
            (edge.target_id + shift) % n_features if edge.target_type == "feature" else edge.target_id,
            edge.weight,
        )
        for edge in edges
    )


if MAIN:
    n_features = len(organism.feature_names)
    shuffled_edges = shuffle_input_edge_targets(graph.edges, n_features=n_features)
    print("exact graph conservation   :", round(edge_conservation_score(graph.edges, n_features), 5))
    print("shuffled targets conservation:", round(edge_conservation_score(shuffled_edges, n_features), 5))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `causal_validate_graph`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Two helpers are given: `intervene_features(feature_acts, ids, mode)` keeps (`"keep"`) or removes (`"ablate"`) the chosen
features, and `faithfulness_curve` calls your function for the first 1, 2, 3 features of a ranking.

Your function reruns the *decoder* on four feature vectors and reads the score each time: the clean one, all zeros,
only the graph's features kept, and the graph's features ablated. It returns

- `faithfulness = 1 - |clean - retained| / |clean - zero|` (1 when the kept features alone reproduce the score), and
- `normalized_damage = |clean - ablated| / |clean - zero|` (1 when removing them wipes out the score).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def intervene_features(feature_acts: t.Tensor, feature_ids: list[int] | tuple[int, ...], *, mode: str) -> t.Tensor:
    """Keep or ablate chosen features before decoding."""

    if feature_acts.ndim != 1:
        raise ValueError("This intervention exercise expects one feature vector.")
    ids = t.as_tensor(feature_ids, dtype=t.long, device=feature_acts.device)
    if ids.numel() and (ids.min().item() < 0 or ids.max().item() >= feature_acts.numel()):
        raise ValueError("feature id out of range.")
    mask = t.zeros_like(feature_acts)
    mask[ids] = 1.0
    if mode == "keep":
        return feature_acts * mask
    if mode == "ablate":
        return feature_acts * (1.0 - mask)
    raise ValueError("mode must be 'keep' or 'ablate'.")


def causal_validate_graph(
    feature_acts: t.Tensor,
    decoder_weight: t.Tensor,
    decoder_bias: t.Tensor,
    readout: t.Tensor,
    feature_ids: list[int] | tuple[int, ...],
) -> CausalValidation:
    """Rerun the decoder after graph retention and ablation interventions."""

    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def score(acts: t.Tensor) -> float:
        return float((decode(acts, decoder_weight, decoder_bias) @ readout.float()).item())

    clean_score = score(feature_acts)
    zero_score = score(t.zeros_like(feature_acts))
    retained_score = score(intervene_features(feature_acts, feature_ids, mode="keep"))
    ablated_score = score(intervene_features(feature_acts, feature_ids, mode="ablate"))
    scale = max(abs(clean_score - zero_score), 1e-12)
    return CausalValidation(
        clean_score,
        zero_score,
        retained_score,
        ablated_score,
        1.0 - abs(clean_score - retained_score) / scale,
        abs(clean_score - ablated_score) / scale,
    )
    # END SOLUTION


def faithfulness_curve(
    feature_acts: t.Tensor,
    decoder_weight: t.Tensor,
    decoder_bias: t.Tensor,
    readout: t.Tensor,
    ranking: list[int] | tuple[int, ...],
    *,
    max_k: int,
) -> t.Tensor:
    """Evaluate graph retention faithfulness for prefixes of a feature ranking."""

    if max_k <= 0 or max_k > len(ranking):
        raise ValueError("max_k must be between one and the ranking length.")
    return t.tensor(
        [
            causal_validate_graph(feature_acts, decoder_weight, decoder_bias, readout, list(ranking[:k])).faithfulness
            for k in range(1, max_k + 1)
        ]
    )


def reconstruction_only_ranking(decoder_weight: t.Tensor) -> tuple[int, ...]:
    """Rank features by decoder norm, a behavior-agnostic reconstruction baseline."""

    norms = decoder_weight.float().norm(dim=-1)
    return tuple(sorted(range(norms.numel()), key=lambda i: (-float(norms[i].item()), i)))


# HIDE
if MAIN:
    tests.test_causal_validate_graph(causal_validate_graph)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write a small `score(acts)` that calls `decode` and then takes the dot product with `readout`. Evaluate it on
`feature_acts`, on zeros, and on `intervene_features(..., mode="keep")` and `mode="ablate"`. **Common bug:** summing the
attribution values instead of rerunning the decoder on the intervened activations.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature result of the toy

We rank the features four ways and keep the first 1, 2 and 3 of each: the **discovered graph** (by attribution), a
**same-size random** set, **shuffled features** (a ranking that points at unrelated features), and a
**reconstruction-only** ranking by decoder norm, which knows nothing about the target score. All four are drawn on the
same axes, next to the ablation damage and the two conservation scores.

**Make a prediction first:** the reconstruction-only ranking picks the features with the biggest decoder vectors. Will
it
keep the warm-square score, or miss it? What does it tell you if it misses?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def plot_signature_result(
    curves: dict[str, t.Tensor],
    damages: dict[str, float],
    edge_scores: dict[str, float],
    *,
    save_path: Path | None = None,
):
    """Plot intervention faithfulness and the required negative controls."""

    import matplotlib.pyplot as plt

    colors = {
        "discovered graph": "#0b6e4f",
        "same-size random": "#6b7280",
        "shuffled features": "#b42318",
        "reconstruction-only": "#a15c00",
    }
    markers = {
        "discovered graph": "o",
        "same-size random": "s",
        "shuffled features": "^",
        "reconstruction-only": "D",
    }
    x_offsets = {
        "discovered graph": 0.0,
        "same-size random": -0.07,
        "shuffled features": 0.0,
        "reconstruction-only": 0.07,
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ks = range(1, len(next(iter(curves.values()))) + 1)
    for label, values in curves.items():
        x_values = [k + x_offsets[label] for k in ks]
        axes[0].plot(
            x_values,
            values.tolist(),
            marker=markers[label],
            linewidth=2.2,
            label=label,
            color=colors[label],
        )
    axes[0].set_title("Retention faithfulness")
    axes[0].set_xlabel("features retained (k)")
    axes[0].set_ylabel("faithfulness")
    axes[0].set_xticks(list(ks))
    axes[0].set_ylim(-0.04, 1.06)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    labels = list(damages)
    axes[1].bar(range(len(labels)), [damages[label] for label in labels], color=[colors[label] for label in labels])
    axes[1].set_title("Ablation damage at k=3")
    axes[1].set_ylabel("normalized score damage")
    axes[1].set_xticks(range(len(labels)), labels, rotation=28, ha="right")
    axes[1].set_ylim(0, 1.06)
    axes[1].grid(axis="y", alpha=0.25)
    for index, label in enumerate(labels):
        axes[1].text(index, damages[label] + 0.025, f"{damages[label]:.2f}", ha="center", fontsize=8)
    edge_labels = list(edge_scores)
    axes[2].bar(range(len(edge_labels)), [edge_scores[label] for label in edge_labels], color=["#356aa0", "#b42318"])
    axes[2].set_title("Incoming-edge conservation")
    axes[2].set_ylabel("conservation score")
    axes[2].set_xticks(range(len(edge_labels)), edge_labels, rotation=20, ha="right")
    axes[2].set_ylim(0, 1.06)
    axes[2].grid(axis="y", alpha=0.25)
    for index, label in enumerate(edge_labels):
        axes[2].text(index, edge_scores[label] + 0.025, f"{edge_scores[label]:.2f}", ha="center", fontsize=8)
    fig.suptitle(
        "Signature result: the recovered graph survives interventions; controls fail", fontsize=14, weight="bold"
    )
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


if MAIN:
    rankings = {
        "discovered graph": graph.feature_ids,
        "same-size random": (3, 1, 2),
        "shuffled features": (5, 1, 3),
        "reconstruction-only": reconstruction_only_ranking(organism.decoder_weight)[:3],
    }
    curves = {
        label: faithfulness_curve(
            output.feature_acts, organism.decoder_weight, organism.decoder_bias, organism.readout, ranking, max_k=3
        )
        for label, ranking in rankings.items()
    }
    damages = {
        label: causal_validate_graph(
            output.feature_acts, organism.decoder_weight, organism.decoder_bias, organism.readout, ranking
        ).normalized_damage
        for label, ranking in rankings.items()
    }
    edge_scores = {
        "exact targets": edge_conservation_score(graph.edges, n_features),
        "shuffled targets": edge_conservation_score(shuffled_edges, n_features),
    }
    fig = plot_signature_result(curves, damages, edge_scores)
    plt.show()
    for label, values in curves.items():
        print(f"{label:20s} faithfulness at k=1,2,3: {[round(float(v), 5) for v in values]}")
    print(
        "ablation damage, graph / random:",
        round(damages["discovered graph"], 5),
        "/",
        round(damages["same-size random"], 5),
    )
    print(
        "conservation, exact / shuffled :",
        round(edge_scores["exact targets"], 5),
        "/",
        round(edge_scores["shuffled targets"], 5),
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_attribution_faithfulness.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The one-feature graph (`red_square`) already keeps 1.25 / 1.60 = 78.1% of the score, adding `red` reaches 90.6%, and
adding `square` reaches 100%. Removing all three features takes the score from 1.60 to 0, so they are necessary as
well as
sufficient. The controls fail in different ways. The random set recovers only 9.4% at k=3 (it happens to contain
`square`).
Shuffled features and the decoder-norm ranking recover nothing: the biggest decoder vectors point along the `style`
output, which the readout ignores. Shuffled edge targets keep the edge count and weights but score 0 on conservation,
so the check is not just counting edges.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Change `color`, `shape` or `top_k_features`. A blue circle should give the sign-reversed counterpart, and a mixed pair
like a red circle should fire only its two basic features, so the conjunction features stay off. Watch how the graph
size, the signs and the faithfulness move together.

**Make a prediction first:** for a red circle, how many features fire, and is the score clearly positive, clearly
negative, or close to zero?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    color = "red"  # "red" or "blue"
    shape = "circle"  # "square" or "circle"
    top_k_features = 3

    play_input = make_toy_input(color, shape)
    play_output = transcoder_forward(
        play_input,
        organism.encoder_weight,
        organism.decoder_weight,
        encoder_bias=organism.encoder_bias,
        decoder_bias=organism.decoder_bias,
    )
    play_attributions = feature_edge_attributions(
        play_input,
        play_output.pre_acts,
        play_output.feature_acts,
        organism.encoder_weight,
        organism.encoder_bias,
        organism.decoder_weight,
        organism.readout,
    )
    play_graph = extract_attribution_graph(
        play_attributions.input_to_feature, play_attributions.feature_to_score, top_k_features=top_k_features
    )
    play_validation = causal_validate_graph(
        play_output.feature_acts,
        organism.decoder_weight,
        organism.decoder_bias,
        organism.readout,
        play_graph.feature_ids,
    )
    print("active features:", [organism.feature_names[i] for i in play_graph.feature_ids])
    print("score:", round(play_validation.clean_score, 5), "| faithfulness:", round(play_validation.faithfulness, 5))
    fig = plot_attribution_graph(organism, play_attributions, play_graph)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_try_it_graph.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

For a red circle, only `red` and `circle` fire: the conjunctions' gates stay closed because their bias is -1.5. `red`
adds +0.20 and `circle` subtracts 0.15 (it writes mostly to the `cool_circle` output), so the score is a small +0.05
and the
two features cancel almost completely. The graph has two feature nodes, not three: with `top_k_features=3` the third
slot
stays empty because only features with a nonzero contribution are kept. Both features together reproduce the score
(faithfulness 1.0), but with a score this small the graph explains very little.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Conservation checks the bookkeeping, and interventions check the behaviour. A graph needs both.
- On the toy, the discovered graph keeps 100% of the score with three features and loses all of it when they are
  removed. A random set, shuffled features, a decoder-norm ranking and shuffled edges all fail.
- None of this proves anything about a real model yet. The toy's replacement is exact by construction, and a trained
  transcoder will not be.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Train a transcoder on GPT-2
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three dictionaries for one MLP

The toy's transcoder was handed to us. On a real model we have to learn one, and the question is what a transcoder buys
over the dictionary you already know. We take GPT-2 Small's layer-8 MLP and train three dictionaries of width 6,144,
each allowed the same number of active features per token (BatchTopK from [6.1], so the sparsity is matched by
construction):

| dictionary | reads | is trained to write | extra |
|---|---|---|---|
| **SAE** on the MLP output | the MLP's *output* `y` | `y` | nothing: it describes the output after the MLP has run |
| **transcoder** | the MLP's *input* `x` (after `ln2`) | `y` | its features stand in for the whole MLP |
| **skip transcoder** | `x` | `y` | plus a linear path `W_skip x`: the features explain only what is *non-linear* |

**A transcoder is the harder task.** It has to predict the MLP's output from its input without seeing the output, so at
equal sparsity we expect a worse fit than the SAE, which reads the thing it is rebuilding. What a transcoder gives in
return is features you can follow *through* the MLP. The skip connection is the usual fix for the hard part: much of an
MLP's job is close to linear, and a skip path lets a few features handle the rest.

**How we measure.** Put the dictionary back into GPT-2 in place of the MLP and compare the model's cross-entropy loss
with two ends: the untouched model (**100%**) and the MLP's output replaced by its average (**0%**). The fraction in
between is the **loss recovered**, as in [6.1].
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Load GPT-2 and the activations

We train on about 300,000 tokens from a pinned slice of pile-10k and test on 300 held-out windows. For each token at
layer 8 we need the MLP's input (`blocks.8.ln2.hook_normalized`) and its output (`blocks.8.hook_mlp_out`). As in
[6.1], the
first position of each window is skipped.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

LAYER = 8


@t.no_grad()
def collect_mlp_activations(model, tokens: t.Tensor, layer: int, batch_size: int = 64) -> Activations:
    """The MLP's input (after ln2) and output at `layer`, one row per token, skipping each window's first position."""
    hooks = [f"blocks.{layer}.ln2.hook_normalized", f"blocks.{layer}.hook_mlp_out"]
    inputs, outputs = [], []
    for start in range(0, tokens.shape[0], batch_size):
        _, cache = model.run_with_cache(tokens[start : start + batch_size], names_filter=hooks, stop_at_layer=layer + 1)
        inputs.append(cache[hooks[0]][:, 1:].reshape(-1, cache[hooks[0]].shape[-1]))
        outputs.append(cache[hooks[1]][:, 1:].reshape(-1, cache[hooks[1]].shape[-1]))
    return Activations(t.cat(inputs), t.cat(outputs))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        from huggingface_hub import hf_hub_download  # noqa: F401  (the released transcoders are downloaded in Part 5)
        from transformer_lens import HookedTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_model = AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_REVISION)
        hf_tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
        gpt2 = HookedTransformer.from_pretrained("gpt2-small", hf_model=hf_model, tokenizer=hf_tokenizer, device=device)
        gpt2.requires_grad_(False)
        train_tokens = sae_utils.load_pile_tokens(hf_tokenizer, 2400)
        eval_tokens = sae_utils.load_pile_tokens(hf_tokenizer, 300, skip=2400)  # different documents
        train_data = collect_mlp_activations(gpt2, train_tokens, LAYER)
        eval_data = collect_mlp_activations(gpt2, eval_tokens, LAYER)
        mean_mlp_output = train_data.y.mean(dim=0)
        print(f"{train_data.x.shape[0]:,} training tokens, {eval_data.x.shape[0]:,} held-out tokens")
        norms = (train_data.x.norm(dim=-1).mean(), train_data.y.norm(dim=-1).mean())
        print(f"mean norm: MLP input {norms[0]:.1f}, MLP output {norms[1]:.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `Transcoder.forward`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

`Transcoder` is one class for all three dictionaries. Its encoder (`encode`, with BatchTopK from [6.1]) is given. You
write
`forward`: call `encode`, decode the features into the output space with `W_dec` and `b_dec`, and, if the transcoder
has a
skip path (`self.W_skip` is not `None`), add `x @ self.W_skip`. Return a `TranscoderStep(reconstruction, acts,
pre_acts)`.
The skip path is zero at initialisation, so a skip transcoder starts out as an ordinary one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class Transcoder(nn.Module):
    """A sparse dictionary from `d_in` to `d_out`. With `skip=True` it adds a linear path from input to output.

    Sparsity comes from BatchTopK (6.1): while training, the `k * batch` largest activations in the batch are kept.
    At evaluation the layer uses a fixed threshold, the running average of the smallest kept activation, so each
    token is handled on its own.
    """

    def __init__(self, d_in: int, d_out: int, width: int, skip: bool = False, k: int = 32, seed: int = 0):
        super().__init__()
        generator = t.Generator().manual_seed(seed)
        self.k, self.skip = k, skip
        self.W_enc = nn.Parameter(t.randn(d_in, width, generator=generator) / d_in**0.5)
        self.b_enc = nn.Parameter(t.zeros(width))
        self.W_dec = nn.Parameter(F.normalize(t.randn(width, d_out, generator=generator), dim=-1))
        self.b_dec = nn.Parameter(t.zeros(d_out))
        self.W_skip = nn.Parameter(t.zeros(d_in, d_out)) if skip else None
        self.register_buffer("threshold", t.zeros(()))

    def encode(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        """Pre-activations and BatchTopK feature activations."""
        pre_acts = x @ self.W_enc + self.b_enc
        if self.training:
            acts = batchtopk_encode(pre_acts, self.k)
            with t.no_grad():
                kept = acts[acts > 0]
                if kept.numel():
                    lowest = kept.min()
                    self.threshold.copy_(lowest if self.threshold == 0 else 0.99 * self.threshold + 0.01 * lowest)
        else:
            acts = batchtopk_encode(pre_acts, self.k, self.threshold)
        return pre_acts, acts

    def forward(self, x: t.Tensor) -> TranscoderStep:
        """Encode `x`, decode the features into the output space and, for a skip transcoder, add `x @ W_skip`."""
        pre_acts, acts = self.encode(x)
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        reconstruction = acts @ self.W_dec + self.b_dec
        if self.W_skip is not None:
            reconstruction = reconstruction + x @ self.W_skip
        return TranscoderStep(reconstruction, acts, pre_acts)
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_transcoder_forward(Transcoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`acts @ self.W_dec + self.b_dec` is the ordinary transcoder's output. For the skip transcoder, add `x @ self.W_skip`
on top, using the *input* `x`, not the features. With no active features the output should be exactly `b_dec + x @
W_skip`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `transcoder_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

With BatchTopK there is no sparsity penalty, so the loss is the reconstruction error. We use the fraction of variance
unexplained: the squared error summed over tokens and dimensions, divided by the same sum for always predicting the
mean output. 0 is perfect and 1 is no better than the mean. **The target is the MLP's output** `y`, not its input: that
is the whole difference from an SAE trained on the same activations.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def transcoder_loss(reconstruction: t.Tensor, target: t.Tensor) -> t.Tensor:
    """Fraction of the target's variance left unexplained: 0 is perfect, 1 is no better than predicting the mean."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    unexplained = (reconstruction - target).pow(2).sum()
    total = (target - target.mean(dim=0)).pow(2).sum()
    return unexplained / total
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_transcoder_loss(transcoder_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The denominator is the target's squared distance from its own mean over the batch, `(target - target.mean(dim=0))`.
Dividing by the mean *square* instead gives a different number whenever the outputs have a large average, which MLP
outputs do.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The training loop is given. It trains an `"sae"` on the MLP's output, or a `"transcoder"` or `"skip"` transcoder on
its input, against the MLP's output, with Adam and a cosine learning-rate schedule, and keeps every decoder row at unit
length. Each training takes under a minute on a laptop GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_dictionary(
    kind: str,
    data: Activations,
    *,
    k: int = 32,
    width: int = 6144,
    steps: int = 3000,
    lr: float = 1e-3,
    batch_size: int = 2048,
    seed: int = 0,
    progress: bool = True,
) -> Transcoder:
    """Train an "sae" (reads the MLP output) or a "transcoder" or "skip" one (read its input) to predict the output."""
    reads = data.y if kind == "sae" else data.x
    dictionary = Transcoder(reads.shape[1], data.y.shape[1], width, skip=kind == "skip", k=k, seed=seed).to(
        reads.device
    )
    dictionary.b_dec.data = data.y.mean(dim=0).clone()
    optimizer = t.optim.Adam(dictionary.parameters(), lr=lr)
    scheduler = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = t.Generator(device=reads.device).manual_seed(seed)
    dictionary.train()
    for _ in tqdm(range(steps), desc=f"{kind} (k={k})", disable=not progress):
        rows = t.randint(0, reads.shape[0], (batch_size,), device=reads.device, generator=generator)
        loss = transcoder_loss(dictionary(reads[rows]).reconstruction, data.y[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        with t.no_grad():  # keep each decoder row at unit length, so a feature's activation sets its size
            dictionary.W_dec.div_(dictionary.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    return dictionary.eval()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `splice_mlp`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Measure how much of the model's loss survives when a dictionary replaces an MLP. Use three runs of the model over
`tokens`,
each averaged over batches:

1. **clean**: no hooks;
2. **zero**: the MLP output (`blocks.{layer}.hook_mlp_out`) set to the constant `ablate_to` at every position but the
   first;
3. **spliced**: the MLP output at every position but the first replaced by `dictionary(source).reconstruction`, where
   `source` is the MLP's input (`ln2.hook_normalized`) if `reads == "input"`, or the MLP's own output if `reads ==
   "output"`.

Return 6.1's `Spliced(recovered, clean, zero, spliced)` with `recovered = (zero - spliced) / (zero - clean)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def splice_mlp(
    model, layer: int, dictionary, tokens: t.Tensor, *, reads: str, ablate_to: t.Tensor, batch_size: int = 64
) -> Spliced:
    """Fraction of the model's loss kept when `dictionary` replaces the MLP at `layer` (6.1's loss recovered).

    `reads` is "input" (the MLP's input, after ln2, as a transcoder does) or "output" (the MLP's own output, as an SAE
    does). The MLP output at every position except the first is replaced by `dictionary(...).reconstruction`. The 0%
    end of the scale replaces it with the constant `ablate_to` instead.
    """
    input_hook, output_hook = f"blocks.{layer}.ln2.hook_normalized", f"blocks.{layer}.hook_mlp_out"
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    saved = {}

    def save_input(act, hook):
        saved["input"] = act

    def splice_hook(act, hook):
        act = act.clone()
        source = saved["input"] if reads == "input" else act
        act[:, 1:] = dictionary(source[:, 1:]).reconstruction
        return act

    def ablate_hook(act, hook):
        act = act.clone()
        act[:, 1:] = ablate_to
        return act

    def mean_loss(hooks):
        losses = [
            model.run_with_hooks(tokens[i : i + batch_size], return_type="loss", fwd_hooks=hooks)
            for i in range(0, tokens.shape[0], batch_size)
        ]
        return float(t.stack(losses).mean())

    clean = mean_loss([])
    zero = mean_loss([(output_hook, ablate_hook)])
    spliced = mean_loss([(input_hook, save_input), (output_hook, splice_hook)])
    return Spliced((zero - spliced) / (zero - clean), clean, zero, spliced)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_splice_mlp(splice_mlp)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A transcoder needs the MLP's *input*, which comes from an earlier hook than the output you overwrite, so save it in one
hook and read it in the next (a dict works). Hooks should `clone()` the activation before writing into it. Use
`model.run_with_hooks(..., return_type="loss", fwd_hooks=[...])` for each of the three runs.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A check that ties this to [6.1]: for an SAE on the MLP's output, with zero as the 0% end, `splice_mlp` should give the
same number as 6.1's `ce_loss_recovered` spliced at `hook_mlp_out`. We train one small SAE just for this check.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        from part1_sae_variants.solutions import ce_loss_recovered

        check_sae = train_dictionary("sae", train_data, width=1024, steps=300, progress=False)
        SAEOutput = namedtuple("SAEOutput", ["reconstruction"])
        mine = splice_mlp(
            gpt2, LAYER, check_sae, eval_tokens[:64], reads="output", ablate_to=t.zeros(768, device=device)
        )
        theirs = ce_loss_recovered(
            gpt2, lambda x: SAEOutput(check_sae(x).reconstruction), eval_tokens[:64], f"blocks.{LAYER}.hook_mlp_out"
        )
        print(f"splice_mlp: {mine.recovered:.4f} | 6.1's ce_loss_recovered: {theirs.recovered:.4f}")
        assert abs(mine.recovered - theirs.recovered) < 1e-4
        del check_sae

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Train them

**Make a prediction first:** at 32 active features per token, will the transcoder recover more of the model's loss than
the SAE, or less? And where will the skip transcoder land?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

TRAIN_STEPS = 6000  # under a minute per dictionary on a laptop GPU

if MAIN:
    if RUN_GPT2:
        dictionaries = {}
        rows = {}
        for kind in ("sae", "transcoder", "skip"):
            dictionaries[kind] = train_dictionary(kind, train_data, k=32, steps=TRAIN_STEPS)
            rows[kind] = utils.evaluate_dictionary(
                gpt2, LAYER, dictionaries[kind], kind, eval_tokens, eval_data, mean_mlp_output, splice_mlp
            )
        display(pd.DataFrame(rows).T.round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

At 32 active features per token the ordering is **SAE (57.9%) > skip transcoder (52.2%) > transcoder (41.2%)**, and
the same
ordering holds at 64 (71.0%, 61.7%, 53.0%, in the next figure). Variance unexplained, which doesn't need the model,
says the same: 0.379
for the SAE, 0.373 for the skip transcoder and 0.432 for the transcoder.

Two things to take from it. First, the SAE has an easier job: it sees the MLP output and rebuilds it, while a transcoder
has to *predict* that output from the MLP's input. Second, the linear skip path closes most of the gap (41.2% to
52.2%), so
a good part of what the MLP does at this layer is nearly linear in its input. Dead features also differ: 6.8% of the
plain
transcoder's features never fired on held-out text, against 0.9% for the skip transcoder and none for the SAE.

Caution: layer 8's MLP matters little to GPT-2's loss (replacing it by its average costs about 0.05 nats), so the
percentages move on differences of a few hundredths of a nat. Read them as an ordering, not as exact values.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature result: loss recovered against sparsity

One sparsity is a point. To see whether the ordering is real we train all three at a second sparsity, 64 active features
per token, and plot loss recovered against the measured L0, with the two ends of the scale drawn on the same axes: the
untouched model at 100%, and the MLP replaced by its average at 0%. We also add the **released layer-8 transcoder** of
Dunefsky et al. (24,576 features, L0 around 70) as a reference point; it is a bigger dictionary trained on far more
text,
so it is not a matched comparison.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        results = {(kind, 32): rows[kind] for kind in rows}
        for kind in ("sae", "transcoder", "skip"):
            dictionary = train_dictionary(kind, train_data, k=64, steps=TRAIN_STEPS)
            results[(kind, 64)] = utils.evaluate_dictionary(
                gpt2, LAYER, dictionary, kind, eval_tokens, eval_data, mean_mlp_output, splice_mlp
            )
            del dictionary
        released_layer8 = utils.load_released_transcoder(LAYER, *RELEASED_TRANSCODERS, device=device)
        released = utils.evaluate_dictionary(
            gpt2, LAYER, released_layer8, "transcoder", eval_tokens, eval_data, mean_mlp_output, splice_mlp
        )
        fig = utils.plot_loss_recovered(results, released)
        plt.show()
        display(pd.DataFrame({f"{kind} k={k}": row for (kind, k), row in results.items()}).T.round(3))
        print(f"released layer-8 transcoder: L0 {released['L0']:.1f}, loss recovered {released['loss recovered']:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_loss_recovered_vs_l0.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Left: loss recovered against the measured L0, with the SAE on top, the skip transcoder in the middle and the plain
transcoder at the bottom, at both sparsities. All three improve when we allow 64 active features instead of 32, and the
ordering doesn't change. Right: the share of the MLP output's variance left unexplained, where lower is better; the
SAE and the skip transcoder end up close, and the plain transcoder is worse at both sparsities.

The star is the released layer-8 transcoder of Dunefsky et al.: loss recovered 45.1% at L0 70.4. It has four times the
width and was trained on much more text, yet at that L0 it sits below all three of our dictionaries at 64 active
features.
It is a reference point, not a comparison: the training budget, the sparsity mechanism and the dictionary width all
differ, and our dictionaries were trained and evaluated on the same kind of text.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- A transcoder is an SAE whose input and target differ: it reads the MLP's input and is trained to write its output.
- At matched L0, the SAE recovers the most loss and the plain transcoder the least. The SAE sees what it rebuilds, the
  transcoder has to predict it.
- A linear skip path recovers part of the gap, because it hands the near-linear part of the MLP to a matrix and leaves
  the features the non-linear remainder.
- The scale is narrow. Removing the whole layer-8 MLP costs only about 0.05 nats here, so each point of loss recovered
  is a tiny change in loss, and the numbers are best read as an ordering.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Virtual weights
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A weight between features that doesn't depend on the input

Take a transcoder at layer 7 and one at layer 8. A layer-7 feature writes its decoder vector into the residual stream.
A layer-8 feature reads the residual stream through its encoder vector. So the strength of the connection from the first
to the second is the dot product of the two vectors:

$$V_{fg} = W_{dec}^{(7)}[f] \cdot W_{enc}^{(8)}[:, g].$$

This is the **virtual weight**. It is fixed by the weights alone: no prompt, no forward pass. When feature $f$ fires
with
activation $a_f$, we expect it to change feature $g$'s pre-activation by about $a_f V_{fg}$.

**The trap.** The residual stream is not the only path. Layer 8's layer norm rescales the vector, and layer 8's
attention
also reads the residual stream, so the virtual weight is a first-order prediction. That is exactly why we test it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `virtual_weights`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

`decoder_l` has shape `(features_l, d_model)` (one row per feature) and `encoder_next` has shape `(d_model,
features_next)`
(one column per feature). Return the `(features_l, features_next)` matrix of dot products. If `target_ids` is given,
return only those columns: the full matrix for two 24,576-wide layers has 600 million entries.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def virtual_weights(
    decoder_l: t.Tensor, encoder_next: t.Tensor, target_ids: t.Tensor | list[int] | None = None
) -> t.Tensor:
    """Weight from each layer-l feature to each layer-(l+1) feature: decoder vector dotted with encoder vector.

    `decoder_l` is `(features_l, d_model)` and `encoder_next` is `(d_model, features_next)`. With `target_ids`, only
    those layer-(l+1) features are returned, so the full matrix never has to exist.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if target_ids is not None:
        encoder_next = encoder_next[:, target_ids]
    return decoder_l @ encoder_next
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_virtual_weights(virtual_weights)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

It is one matrix product with no transpose: `decoder_l @ encoder_next`. Select the columns of `encoder_next` first when
`target_ids` is given. Don't normalise the vectors: the decoder rows of the released transcoders are not unit length,
and
their length is part of the connection's strength.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do virtual weights predict what happens?

We load the released GPT-2 transcoders for layers 7 and 8 (Dunefsky et al., 24,576 features each, about 0.3 GB). The
test
for 20 prompts from held-out text: take position 60 of the prompt, find the layer-8 feature that is most active there,
and
look at the layer-7 features that are active at the same position. For each one, `ablation_check` compares

- the **prediction** `a_f * V_{fg}` (a number, from the weights), with
- the **measurement**: remove that feature's contribution from the layer-7 MLP output, rerun the model, and see how
   far the
  target's pre-activation drops (layer norm and attention included).

The **control** is the same prediction with the layer-7 decoder rows shuffled among features: the same numbers,
attached to
the wrong features. We compare the predictions to the measurements by rank correlation.

**Rank correlation, in one line.** Spearman's correlation compares *orderings* and ignores sizes: if the prediction puts
the sources in the same order as the measurement it is 1, if the two orders are unrelated it is about 0, and if one is
the reverse of the other it is -1. Order is the right thing to compare here, because a prediction and a measurement
are in
different units.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`ablation_check` is given: it does one prompt. It finds the layer-7 features that are active at `position`, computes
each one's
prediction with your `virtual_weights`, and measures each one's real effect by subtracting its contribution from the
layer-7 MLP output and rerunning the model up to layer 8. It also computes the shuffled-decoder control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def ablation_check(
    model, source, target, layer: int, tokens: t.Tensor, position: int, target_feature: int, shuffle_seed: int = 0
):
    """For one prompt: what virtual weights predict, and what removing each active layer-`layer` feature really does.

    The target is one feature of the next layer's transcoder. Predicted effect of a source feature: its activation times
    its virtual weight. Measured effect: the drop in the target's pre-activation when the source's contribution
    (activation times decoder vector) is subtracted from the MLP output at `position`. The control repeats the
    prediction with the decoder rows shuffled among features.
    """
    out_hook, next_input = f"blocks.{layer}.hook_mlp_out", f"blocks.{layer + 1}.ln2.hook_normalized"
    prefix = tokens[:, : position + 1]
    _, cache = model.run_with_cache(
        prefix, names_filter=[f"blocks.{layer}.ln2.hook_normalized", next_input], stop_at_layer=layer + 2
    )
    acts = F.relu(cache[f"blocks.{layer}.ln2.hook_normalized"][0, position] @ source.W_enc + source.b_enc)
    active = acts.nonzero().squeeze(-1)
    clean_pre = cache[next_input][0, position] @ target.W_enc[:, target_feature] + target.b_enc[target_feature]
    weights = virtual_weights(source.W_dec, target.W_enc, [target_feature])[:, 0]
    shuffled = virtual_weights(
        source.W_dec[
            t.randperm(source.W_dec.shape[0], generator=t.Generator().manual_seed(shuffle_seed)).to(acts.device)
        ],
        target.W_enc,
        [target_feature],
    )[:, 0]

    def remove_each(act, hook):
        act = act.clone()
        act[t.arange(len(active)), position] -= acts[active, None] * source.W_dec[active]
        return act

    saved = {}
    model.run_with_hooks(
        prefix.expand(len(active), -1),
        stop_at_layer=layer + 2,
        fwd_hooks=[(out_hook, remove_each), (next_input, lambda act, hook: saved.update(x=act))],
    )
    ablated_pre = saved["x"][:, position] @ target.W_enc[:, target_feature] + target.b_enc[target_feature]
    return acts[active] * weights[active], acts[active] * shuffled[active], clean_pre - ablated_pre

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def run_ablation_checks(model, source, target, layer, token_windows, position=60, n_prompts=20):
    """One `ablation_check` per prompt, on the layer-(l+1) feature that is most active at `position`."""
    checks = []
    for i in range(n_prompts):
        window = token_windows[i : i + 1]
        _, cache = model.run_with_cache(
            window[:, : position + 1], names_filter=[f"blocks.{layer + 1}.ln2.hook_normalized"], stop_at_layer=layer + 2
        )
        target_acts = F.relu(
            cache[f"blocks.{layer + 1}.ln2.hook_normalized"][0, position] @ target.W_enc + target.b_enc
        )
        feature = int(target_acts.argmax())
        predicted, shuffled, measured = ablation_check(
            model, source, target, layer, window, position, feature, shuffle_seed=i
        )
        checks.append({"target": feature, "predicted": predicted, "shuffled": shuffled, "measured": measured})
    return checks

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        released_layer7 = utils.load_released_transcoder(7, *RELEASED_TRANSCODERS, device=device)
        checks = run_ablation_checks(gpt2, released_layer7, released_layer8, 7, eval_tokens)
        summary = utils.summarise_checks(checks)
        print(f"{summary['n_sources']:.0f} active layer-7 features per prompt on average, 20 prompts")
        print(
            f"rank correlation, prediction vs measurement: virtual weights {summary['spearman']:.3f}, "
            f"shuffled decoder rows {summary['spearman_shuffled']:.3f}"
        )
        print(
            f"prompts where the 5 largest predicted effects include the largest measured one: "
            f"{summary['top5_hit']:.2f} (shuffled {summary['top5_hit_shuffled']:.2f})"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** will the rank correlation between predicted and measured effects, averaged over the 20
prompts,
be near 0, near 0.5, or near 1? And what will it be for the shuffled control?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        fig = utils.plot_virtual_weight_check(checks)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_virtual_weights_check.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Each red dot on the left is one layer-7 feature in one prompt. The horizontal axis is the prediction (activation times
virtual weight), the vertical axis is the measured drop of the layer-8 feature when that layer-7 feature is removed.
Both
are divided by the largest value in that prompt. The red dots lie along a diagonal and the grey dots, which use shuffled
decoder rows, form a cloud with no trend.

On the right, each dot is one prompt. Across the 20 prompts the rank correlation between prediction and measurement
averages 0.639, against -0.009 for the shuffled rows; the largest measured effect is among the five largest predictions
in 95% of prompts, against 40% for the shuffled rows. The weights are not exact: they ignore layer norm and anything
that happens between the two layers other than the feature's own write, which is why the points scatter around the
diagonal and the correlation is not 1.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Pick a layer-8 feature and look at what it responds to and what feeds it. `feature` is a layer-8 feature id from the
released transcoder (the one the first prompt used is a good start). The cell prints the five text windows where it
fires
most on held-out text, then the five layer-7 features with the largest virtual weight into it, each with its own top
window.

**Make a prediction first:** will the top-weight layer-7 features fire on similar text to the layer-8 feature, or on
different text?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        feature = checks[0]["target"]  # change me: any id from 0 to 24,575

        layer7_data = collect_mlp_activations(gpt2, eval_tokens, 7)
        print(f"layer-8 feature {feature}")
        utils.show_top_windows(gpt2, eval_tokens, released_layer8, eval_data.x, feature, n=5)
        sources = virtual_weights(released_layer7.W_dec, released_layer8.W_enc, [feature])[:, 0].topk(5)
        for weight, source in zip(sources.values.tolist(), sources.indices.tolist()):
            print(f"\nlayer-7 feature {source}, virtual weight {weight:+.3f}")
            utils.show_top_windows(gpt2, eval_tokens, released_layer7, layer7_data.x, source, n=2)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

For the feature we looked at (layer 8, feature 6990) it fires on an opening bracket after `=`, in LaTeX and in code.
Two of
the five layer-7 features with the largest virtual weights fire on an opening parenthesis too, one fires on the token
after `=`, and the other two fire on unrelated tokens, a word fragment inside a file name and the dot of an
abbreviation. So the answer is mixed: a large virtual weight marks a *candidate* upstream feature, and some of them are
the ones you would expect, but the weight alone doesn't tell you whether the earlier feature fires on the same text.
That
fits the 0.639 rank correlation above, which is high but not 1. Change `feature` to try another.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- A virtual weight is the dot product of an earlier feature's decoder vector and a later feature's encoder vector. It
  needs no input, so you can read a whole layer's connections off the weights.
- On 20 prompts, the prediction `activation * virtual weight` tracks the measured effect of ablating the source feature
  (the rank correlation is in the table above), while the shuffled-decoder control does not. The weights carry the
  structure.
- It is a first-order prediction: it ignores the layer norm and attention in between, and it says nothing about which of
  the features actually fire for a given prompt. That part needs the activations.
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
You've replaced an MLP exactly on a toy, tested its graph against controls, trained three kinds of dictionary on GPT-2
and
checked virtual weights against interventions. We ran five more experiments, each changing one thing, and we haven't
shown
you any of them. Before you see them, predict them.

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

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking
gives a point for every pair of runs you put in the right order. The score is for you: it isn't saved or sent anywhere.
Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

Questions 3 to 5 use GPT-2, so they need the GPU run; on a CPU, answer them anyway and skip their reveals.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Keep only the single features &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** On the red-square toy, keeping the discovered graph's first three features (`red_square`, `red`,
`square`) reproduced the score, and keeping `red_square` alone kept 78% of it.

**This question changes.** You keep only `red` and `square`, and drop the conjunction.

```diff
- causal_validate_graph(acts, W_dec, b_dec, readout, [4, 0, 2])
+ causal_validate_graph(acts, W_dec, b_dec, readout, [0, 2])
```

The faithfulness (1 means the kept features reproduce the score, 0 means none of it) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.5 | 0.5 to 0.7 | 0.7 to 0.9 | 0.9 or more |

## Q2. Remove only the conjunction &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Ablating all three features took the score from 1.60 to 0. `red_square` contributes +1.25 and its
two input paths sum to +5.00 before the bias edge.

**This question changes.** You ablate only `red_square` and keep the other two features.

```diff
- causal_validate_graph(acts, W_dec, b_dec, readout, [4, 0, 2]).ablated_score
+ causal_validate_graph(acts, W_dec, b_dec, readout, [4]).ablated_score
```

The score that is left is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0 | 0 to 0.3 | 0.3 to 0.7 | 0.7 to 1.1 | 1.1 or more |

## Q3. Half the active features &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At 32 and 64 active features per token you trained an SAE on the MLP output, a transcoder and a
skip
transcoder on GPT-2's layer 8, and plotted loss recovered against L0.

**This question changes.** You halve the sparsity budget to 16 active features per token, and train all three again.

```diff
- train_dictionary(kind, train_data, k=32, steps=TRAIN_STEPS)
+ train_dictionary(kind, train_data, k=16, steps=TRAIN_STEPS)
```

Order the three runs by loss recovered on held-out text, from lowest to highest, with `=` for two runs within 0.03 of
each
other. **A** is the SAE, **B** the transcoder and **C** the skip transcoder. Write it like `C < B = A`.

## Q4. A transcoder at layer 2 &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** At layer 8 the plain transcoder with 32 active features recovered 41.2% of the model's loss.
Replacing the whole layer-8 MLP by its average costs only about 0.05 nats.

**This question changes.** You train the same transcoder, at the same sparsity, on the **layer-2** MLP instead.

```diff
- LAYER = 8
+ LAYER = 2
```

The loss recovered (replacing layer 2's MLP by its average is the 0% end) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.7 | 0.7 to 0.85 | 0.85 to 0.95 | 0.95 or more |

## Q5. How much does the skip path carry? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** The skip transcoder at layer 8 recovered more loss than the plain one at the same sparsity, and its
skip path `x @ W_skip` started at zero.

**This question changes.** You keep only the skip path, evaluating the held-out tokens through `x @ W_skip` alone.

```diff
- skip_transcoder(x).reconstruction
+ x @ skip_transcoder.W_skip
```

The share of the skip transcoder's output variance (over held-out tokens, after subtracting the mean) that this skip
path
carries on its own is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.2 | 0.2 to 0.35 | 0.35 to 0.5 | 0.5 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score. For Q3, write an ordering such as `"C < B = A"`.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # e.g. "C < B = A": lowest to highest, = for a tie within 0.03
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
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("a", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("B < C = A"),
        "Q4": Interval("b", points=4),
        "Q5": Interval("d", points=4),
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
<summary>Reveal - Q1: keep only the single features</summary>

**Answer: a (0.21875).** Keeping `red` and `square` retains 0.20 + 0.15 = 0.35 of the 1.60 score, so
faithfulness is 1 - |1.60 - 0.35| / 1.60 = 0.21875. The mental model is Part 3's curve: `red_square` alone kept 78%,
and the other two features together carry only 22%. If you chose c, you may have expected two of the three
features to carry two thirds of the score. Their contributions differ too much for that.
</details>

<details>
<summary>Reveal - Q2: remove only the conjunction</summary>

**Answer: c (0.35).** Ablating `red_square` removes its 1.25 and leaves 0.20 + 0.15 = 0.35. This is the
mirror of Q1: the same two small features, now carrying the score on their own. If you chose "below 0", you may have
let the
bias edge (-3.75) pull the answer down: the bias is already inside the feature's 1.25.
</details>

<details>
<summary>Reveal - Q3: half the active features</summary>

**Answer: B < C = A.** Loss recovered at 16 active features (seed 0): SAE 0.472, transcoder 0.328, skip transcoder
0.463, measured L0 19.6, 16.7 and 17.2. The transcoder is clearly lowest. The SAE and the skip transcoder are 0.009
apart, which is inside the 0.03 tolerance, so the key is a tie between them. At 32 active features the gap between
those two was 0.057 (0.579 against 0.522), so the skip path does not keep the same distance from the SAE at every
sparsity.
</details>

<details>
<summary>Reveal - Q4: a transcoder at layer 2</summary>

**Answer: b (61.1%).** Higher, 0.611 against 0.412 at layer 8, with a similar L0 (32.8). The same recipe recovers more
of the loss at layer 2, so the layer-8 result in Part 4 is a statement about that layer, not about transcoders in
general. We did not test why.
</details>

<details>
<summary>Reveal - Q5: how much does the skip path carry?</summary>

**Answer: d (0.401).** The skip path alone, `x @ W_skip`, carries 40.1% of the variance of the skip transcoder's full
output. It is a dense 768 by 768 matrix with no features to name, so a feature-level graph leaves it out. Variance is
not loss, so this is not the share of the behavior the graph misses, but it is a reason the skip transcoder fits
better (52.2% against 41.2% in Part 4) and a reason to ask what the skip path computes.
If you chose a because the skip weights started at zero, remember that training updates them too.
</details>

## What this quiz tested

- **Q1 and Q2** check that you can separate where the toy's score comes from: the conjunction carries most of it.
- **Q3** asks whether Part 4's ordering survives a tighter sparsity budget.
- **Q4** asks whether replacing an MLP is equally easy at every layer, and how the size of the gap you recover against
  depends on how much the layer matters.
- **Q5** asks you to put a number on what a skip connection does.

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. The three
trainings
for Q3 and the one for Q4 are why it takes a few minutes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES_Q1 = [0.3, 0.5, 0.7, 0.9]
EDGES_Q2 = [0.0, 0.3, 0.7, 1.1]
EDGES_Q4 = [0.5, 0.7, 0.85, 0.95]
EDGES_Q5 = [0.05, 0.2, 0.35, 0.5]

if MAIN:
    toy_args = (output.feature_acts, organism.decoder_weight, organism.decoder_bias, organism.readout)
    q1 = causal_validate_graph(*toy_args, [0, 2]).faithfulness
    q2 = causal_validate_graph(*toy_args, [4]).ablated_score
    print(f"Q1: keep red and square only: faithfulness {q1:.5f}")
    print(f"Q2: ablate only red_square: score left {q2:.5f}")
    assert letter(q1, EDGES_Q1) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
    fig, (ax_toy, ax_q3, ax_q4, ax_q5) = plt.subplots(1, 4, figsize=(16, 4.2), constrained_layout=True)
    ax_toy.bar(["Q1\nkeep red,\nsquare", "Q2\nablate\nred_square"], [q1, q2], color="#2a6f97")
    ax_toy.set(title="Toy: faithfulness (Q1), score left (Q2)", ylim=(0, 1.0))
    if RUN_GPT2:
        q3_rows = {}
        for run, kind in zip("ABC", ("sae", "transcoder", "skip")):
            dictionary = train_dictionary(kind, train_data, k=16, steps=TRAIN_STEPS)
            q3_rows[run] = utils.evaluate_dictionary(
                gpt2, LAYER, dictionary, kind, eval_tokens, eval_data, mean_mlp_output, splice_mlp
            )
        q3_values = {run: row["loss recovered"] for run, row in q3_rows.items()}
        q3_ranking = Ranking.from_values(q3_values, eps=0.03)
        print(
            "Q3: loss recovered at 16 active features:",
            {run: round(v, 3) for run, v in q3_values.items()},
            "->",
            q3_ranking.key_text,
        )
        print("    measured L0:", {run: round(row["L0"], 1) for run, row in q3_rows.items()})
        assert q3_ranking.key_text == quiz.questions["Q3"].key_text, "Q3 key has drifted"
        ax_q3.bar(
            ["A SAE", "B transcoder", "C skip"],
            [100 * v for v in q3_values.values()],
            color=[utils.COLORS[k] for k in ("sae", "transcoder", "skip")],
        )

        layer2_train = collect_mlp_activations(gpt2, train_tokens, 2)
        layer2_eval = collect_mlp_activations(gpt2, eval_tokens, 2)
        layer2_tc = train_dictionary("transcoder", layer2_train, k=32, steps=TRAIN_STEPS)
        q4_row = utils.evaluate_dictionary(
            gpt2, 2, layer2_tc, "transcoder", eval_tokens, layer2_eval, layer2_train.y.mean(dim=0), splice_mlp
        )
        q4 = q4_row["loss recovered"]
        print(
            f"Q4: layer-2 transcoder, k=32: loss recovered {q4:.3f} (L0 {q4_row['L0']:.1f}); "
            f"layer 8 was {rows['transcoder']['loss recovered']:.3f}"
        )
        assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
        ax_q4.bar(["layer 2", "layer 8"], [100 * q4, 100 * rows["transcoder"]["loss recovered"]], color="#c1121f")

        q5 = utils.skip_share(dictionaries["skip"], eval_data)
        print(f"Q5: share of the skip transcoder's output variance carried by x @ W_skip alone: {q5:.3f}")
        assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
        ax_q5.bar(["skip path\nalone"], [q5], color="#2d6a4f")
    ax_q3.set(title="Q3: loss recovered at k=16 (%)")
    ax_q4.set(title="Q4: plain transcoder, loss recovered (%)")
    ax_q5.set(title="Q5: share of output variance", ylim=(0, 1))
    print("The written key matches these runs.")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

Four panels, one per question. The first two bars are the toy answers: 0.22 faithfulness for keeping only `red` and
`square`, and 0.35 of the score left when only `red_square` is ablated. The second panel is loss recovered at 16 active
features for the three runs of Q3, with the SAE and the skip transcoder nearly level and the plain transcoder lower. The
third compares the plain transcoder at layer 2 (61.1%) and layer 8 (41.2%). The last is the skip path's share of the
output
variance, 0.401.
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
## Hunt a missing edge

A graph implementation can keep every node name and still silently drop an inhibitory edge. The cell below removes
`bias -> red_square` from the exact graph. Use the per-feature residual (incoming minus outgoing) to find which node
is wrong,
then change `suspect_feature` or remove a positive edge instead.

**Make a prediction first:** which feature will have the largest residual, and what will the conservation score be?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    suspect_feature = organism.feature_names.index("red_square")  # change me
    corrupted_edges = tuple(
        edge
        for edge in graph.edges
        if not (edge.source_type == "bias" and edge.target_type == "feature" and edge.target_id == suspect_feature)
    )
    incoming = t.zeros(n_features)
    outgoing = t.zeros(n_features)
    for edge in corrupted_edges:
        if edge.target_type == "feature":
            incoming[edge.target_id] += edge.weight
        elif edge.source_type == "feature" and edge.target_type == "score":
            outgoing[edge.source_id] += edge.weight
    residual = (incoming - outgoing).abs()
    anomaly = int(residual.argmax())
    print("largest residual:", organism.feature_names[anomaly], round(float(residual[anomaly]), 5))
    print("conservation score:", edge_conservation_score(corrupted_edges, n_features))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

`red_square` has the largest residual, 3.75 (the missing bias edge), and the conservation score collapses to 0. A global
sum would hide this, because the other features still balance; the per-feature residual points at the guilty node.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open exercise: the greater-than circuit through released transcoders

Dunefsky et al. trace one published circuit with these transcoders: GPT-2 completing "The war lasted from the year
1732 to
the year 17" with a two-digit year *greater than* 32. [1.4.2] already walks through released transcoders and the
circuit-tracing workflow, and [8.7] builds attribution graphs across layers. Here is a starter: how much of the
greater-than behaviour survives when the layer-8 MLP is replaced by the released transcoder, or by its average?

Your task is open: find which layer-8 transcoder features carry the effect, and which layer-7 features feed them, using
`virtual_weights` and `ablation_check` from this lesson.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def greater_than_probability(model, prompt: str, hooks=()) -> float:
    """Probability that the next two-digit year token is above the start year, among the 100 such tokens."""
    start = int(prompt.split("year ")[1][:4][2:])
    logits = model.run_with_hooks(model.to_tokens(prompt), fwd_hooks=list(hooks))[0, -1]
    two_digit = logits[[model.to_single_token(f"{n:02d}") for n in range(100)]].softmax(-1)
    return float(two_digit[start + 1 :].sum())


if MAIN:
    if RUN_GPT2:
        prompt = "The war lasted from the year 1732 to the year 17"
        saved = {}
        keep_input = (f"blocks.{LAYER}.ln2.hook_normalized", lambda act, hook: saved.update(x=act))
        replace = (
            f"blocks.{LAYER}.hook_mlp_out",
            lambda act, hook: t.cat([act[:, :1], released_layer8(saved["x"][:, 1:]).reconstruction], dim=1),
        )
        average = (
            f"blocks.{LAYER}.hook_mlp_out",
            lambda act, hook: t.cat([act[:, :1], mean_mlp_output.expand(1, act.shape[1] - 1, -1)], dim=1),
        )
        print("P(year > 32), model            :", round(greater_than_probability(gpt2, prompt), 3))
        print(
            "P(year > 32), MLP 8 -> released :", round(greater_than_probability(gpt2, prompt, [keep_input, replace]), 3)
        )
        print("P(year > 32), MLP 8 -> average  :", round(greater_than_probability(gpt2, prompt, [average]), 3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - what we found</summary>

With the layer-8 MLP replaced by the released transcoder, the probability of a year above 32 goes from 0.979 to 0.969.
Replacing
it by its average instead gives 0.879. So on this prompt the layer-8 MLP is worth about 0.10 of probability, and the
transcoder keeps almost all of that. One prompt and one layer prove little, but this is the check to run before you
trust
a transcoder's attribution graph for a behavior: does splicing the transcoders in leave the behavior intact? [1.4.2]
builds
the full greater-than circuit.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **The toy is exact because we built it.** A learned transcoder only approximates its MLP, so a real attribution graph
  also needs error nodes for what the features miss, and a frozen attention pattern. That machinery is in [1.4.2] and
  [8.7]. Here the graph is read off one small MLP, not traced through GPT-2.
- **One layer, one model, one seed.** Everything in Part 4 is GPT-2 Small's layer 8, 300,000 training tokens, 6,000
   steps and
  a width of 6,144. The ordering of the three dictionaries could change with a bigger dictionary, more data, or another
  layer: Q4 already shows the layer matters.
- **Loss recovered is a narrow scale at layer 8.** Replacing the whole MLP by its average costs only about 0.05 nats, so
  a few hundredths of a nat is the difference between 40% and 60%. Read the numbers as an ordering, and note that the
  released transcoder is not a matched comparison: it has four times the width and was trained on much more text.
- **We measured fit, not interpretability.** An SAE, a transcoder and a skip transcoder with the same loss recovered can
  still have features of very different quality. The papers in the reading list compare interpretability; we didn't.
- **A skip path is a dense matrix.** `W_skip` is 768 by 768 and has no features to name, so whatever it carries is
  invisible to a feature-level graph. Q5 asks how much that is.
- **Virtual weights are a first-order prediction.** The check is 20 prompts, one position and one target feature each,
   and
  it measures the target's pre-activation, not the model's output. It ignores layer norm and attention by construction,
  and it says nothing about which features fire.

## Further reading

- [Transcoders Find Interpretable LLM Feature Circuits](https://arxiv.org/abs/2406.11944) (Dunefsky et al., 2024), the
  transcoder, its comparison with SAEs, and the released GPT-2 transcoders used in Part 5.
- [Transcoders Beat Sparse Autoencoders for Interpretability](https://arxiv.org/abs/2501.18823) (Paulo et al., 2025),
   the
  skip transcoder and the comparison with SAEs at scale.
- [Circuit Tracing: Revealing Computational Graphs in Language
   Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
  (Anthropic, 2025), the replacement model and attribution graphs that the toy mirrors.
- [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) for
  applications and intervention caveats.
'''
