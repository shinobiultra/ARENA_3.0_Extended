# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
 {"title": "Token-position games", "icon": "1-circle-fill", "subtitle": "38%"},
 {"title": "Modality and region games", "icon": "2-circle-fill", "subtitle": "42%"},
 {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "15%"},
 {"title": "Bonus", "icon": "star", "subtitle": "5%"}
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [16.7] TokenSHAP and Region SHAP for LLMs and VLMs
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
A prompt score and an image-caption score both admit Shapley explanations. Predict which facts an
attribution can establish only after the players, replacement intervention and utility are fixed.
For the token game, forecast whether deleting either member of a redundant pair from the full prompt
must reveal the pair's shared credit. For the separate region game, forecast which control would
make an attractive attribution unconvincing.

'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [16.2] KernelSHAP and PartitionSHAP.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Token-position games

> ##### Learning Objectives
>
> - Implement position-preserving masking, exact Shapley and permutation sampling.
> - Compare deletion, dummy/position/shuffled controls and Monte Carlo convergence.
> - Diagnose changes caused by player grouping and unobserved correlated-token coalitions.

### 2️⃣ Modality and region games

> ##### Learning Objectives
>
> - Enumerate finite games and test efficiency before attributing model scores.
> - Keep modality replacement and object/background/OCR replacement as separate estimands.
> - Inspect every rendered coalition and caption control before interpreting the pinned CLIP result.

### 🎯 Held-out Quiz

The same prompt still scores nine. The same red square still fills the frame. You'll predict what
happens to their credit when we change how we ask the question.

> ##### Learning Objectives
>
> - Predict how a new mask or a change to the other players affects a token's credit.
> - Compare signed controls and test how much CLIP's answer depends on the caption.

### ☆ Bonus

Design a control that separates color, shape and the printed word.

### Scope

Token players are fixed prompt positions replaced by `[MASK]`. The modality game replaces a whole
image and caption against explicit distractor/neutral inputs. Region players toggle rendered object,
background and OCR components while holding the target caption fixed. Each game has its own utility
and empty-coalition baseline; their player spaces and attribution units are not aligned or pooled.
The exact toy games and pinned CLIP result support different claims.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

from __future__ import annotations

from types import SimpleNamespace

MAIN = __name__ == "__main__"


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Token-position games
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### [16.4] TokenSHAP and TokenShapley

## Core Question

> **Claim.** By the end of this notebook, you will have shown that exact token-position
> Shapley values recover a necessary token, share credit across a redundant pair, and split
> a context interaction fairly, while deletion, random-token, position-only, and shuffled-value
> controls fail; you will also exhibit exact cases where tokenization and masking change the answer.

A score of `9` is attached to the prompt:

```text
Please approve allow urgent transfer
```

The word `transfer` is necessary. `approve` and `allow` are redundant: either one unlocks the same
two points. `urgent` contributes three points only together with `transfer`. `Please` is a
distractor. Before calculating anything, predict which method will notice that deleting either
redundant word from the full prompt changes nothing.

The exact game is

$$v(S)=x_T\left(4 + 2\,\mathbb{1}[x_A \lor x_L] + 3x_U\right).$$

We can evaluate all `2**5 = 32` coalitions, so every approximation and baseline has an exact oracle.

## Learning goals

- define the player set and position-preserving masking intervention;
- implement exact and permutation-sampled token Shapley values;
- compare global Shapley credit with local leave-one-out and a position-only control;
- diagnose redundancy and synergy with finite second differences;
- change the player grouping when one concept is split into subword tokens;
- show why perfectly correlated tokens do not identify off-manifold attribution;
- quantify Monte Carlo error over budgets and seeds.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

import itertools
import math
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch as t

chapter = "chapter16_shapley_attribution_baselines"
section = "part4_tokenshap_token_shapley"
if MAIN:
    token_root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
if MAIN:
    exercises_dir = token_root_dir / chapter / "exercises"
if MAIN:
    section_dir = exercises_dir / section
if MAIN:
    figure_path = token_root_dir / chapter / "exercises" / "part7_token_region_shap" / "media" / "tokenshap_exact_signature.png"
if MAIN:

    for path in (token_root_dir, exercises_dir):
        if str(path) not in sys.path:
            sys.path.append(str(path))

from chapter16_shapley_attribution_baselines.exercises.part4_tokenshap_token_shapley import tests as token_tests

Coalition = frozenset[int]
MASK_TOKEN = "[MASK]"
TOKENS = ("Please", "approve", "allow", "urgent", "transfer")
RANDOM_CONTROL_TOKENS = ("Please", "approve", "allow", "banana", "transfer")
SPLIT_TOKENS = ("Please", "approve", "allow", "urgent", "trans", "##fer")

@dataclass(frozen=True)
class CorrelatedPairAudit:
    observed_max_abs_difference: float
    off_manifold_max_abs_difference: float
    redundancy_shapley: t.Tensor
    synergy_shapley: t.Tensor
    attribution_max_abs_difference: float
    identified_from_observed_support: bool


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 - build the masked token game

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement coalition enumeration, position-preserving masking, the exact score, and the complete
value table. The full prompt scores `9`; every coalition without `transfer` scores `0`.

<details>
<summary>Help - derive the invariant</summary>

Build one masked tuple first. Then loop over the powerset and call the score on each tuple. The
empty coalition is the fully masked baseline.

</details>

<details>
<summary>Common bug</summary>

Deleting tokens shifts later positions and changes the game. Replace absent positions with the
declared mask token.

</details>

<details>
<summary>Expected output</summary>

```text
All tests in `test_mask_tokens_and_coalition_values_preserve_positions` passed!
```

</details>

<details>
<summary>Interpretation</summary>

The score function is the ground truth. Masking defines what an absent player means, so it is part
of the scientific claim.

</details>

<details>
<summary>Solution</summary>

```python
def token_all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    players = range(num_players)
    return tuple(
        frozenset(group)
        for size in range(num_players + 1)
        for group in itertools.combinations(players, size)
    )

def mask_tokens(tokens, coalition, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    if not token_tuple:
        raise ValueError("tokens must be nonempty.")
    keep = frozenset(coalition)
    if not keep.issubset(range(len(token_tuple))):
        raise ValueError("coalition contains an out-of-range token position.")
    return tuple(token if i in keep else mask_token for i, token in enumerate(token_tuple))

def structured_token_score(tokens, *, redundant_mode="or") -> float:
    if redundant_mode not in {"or", "and"}:
        raise ValueError("redundant_mode must be 'or' or 'and'.")
    present = set(tokens)
    transfer = "transfer" in present
    approve, allow = "approve" in present, "allow" in present
    gate = (approve or allow) if redundant_mode == "or" else (approve and allow)
    return float(transfer * (4.0 + 2.0 * gate + 3.0 * ("urgent" in present)))

def token_coalition_values(tokens, score_fn, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    if not token_tuple:
        raise ValueError("tokens must be nonempty.")
    return {
        coalition: float(score_fn(mask_tokens(token_tuple, coalition, mask_token=mask_token)))
        for coalition in token_all_coalitions(len(token_tuple))
    }
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def token_all_coalitions(num_players: int) -> tuple[Coalition, ...]:
#     raise NotImplementedError()

# def mask_tokens(tokens, coalition, *, mask_token=MASK_TOKEN):
#     raise NotImplementedError()

# def structured_token_score(tokens, *, redundant_mode="or") -> float:
#     raise NotImplementedError()

# def token_coalition_values(tokens, score_fn, *, mask_token=MASK_TOKEN):
#     raise NotImplementedError()
# if MAIN:

#     token_tests.test_mask_tokens_and_coalition_values_preserve_positions(
#         mask_tokens, token_coalition_values, structured_token_score
#     )

# END EXERCISE
# SOLUTION
def token_all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    players = range(num_players)
    return tuple(
        frozenset(group)
        for size in range(num_players + 1)
        for group in itertools.combinations(players, size)
    )

def mask_tokens(tokens, coalition, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    if not token_tuple:
        raise ValueError("tokens must be nonempty.")
    keep = frozenset(coalition)
    if not keep.issubset(range(len(token_tuple))):
        raise ValueError("coalition contains an out-of-range token position.")
    return tuple(token if i in keep else mask_token for i, token in enumerate(token_tuple))

def structured_token_score(tokens, *, redundant_mode="or") -> float:
    if redundant_mode not in {"or", "and"}:
        raise ValueError("redundant_mode must be 'or' or 'and'.")
    present = set(tokens)
    transfer = "transfer" in present
    approve, allow = "approve" in present, "allow" in present
    gate = (approve or allow) if redundant_mode == "or" else (approve and allow)
    return float(transfer * (4.0 + 2.0 * gate + 3.0 * ("urgent" in present)))

def token_coalition_values(tokens, score_fn, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    if not token_tuple:
        raise ValueError("tokens must be nonempty.")
    return {
        coalition: float(score_fn(mask_tokens(token_tuple, coalition, mask_token=mask_token)))
        for coalition in token_all_coalitions(len(token_tuple))
    }
# HIDE
if MAIN:

    token_tests.test_mask_tokens_and_coalition_values_preserve_positions(
        mask_tokens, token_coalition_values, structured_token_score
    )

# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 - compute exact token Shapley values

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Implement the factorial-weighted marginal-contribution formula. Validate table completeness first so
a missing counterfactual cannot silently become zero.

<details>
<summary>Help - derive the invariant</summary>

For player i and coalition S not containing i, weight v(S union {i}) - v(S) by |S|!(n-|S|-1)!/n!.

</details>

<details>
<summary>Common bug</summary>

Averaging coalition sizes uniformly uses the wrong weights. Shapley averages marginal effects over
player orderings.

</details>

<details>
<summary>Expected output</summary>

```text
All tests in `test_exact_shapley_recovers_known_token_roles` passed!
```

</details>

<details>
<summary>Interpretation</summary>

The expected vector is `[0, 1/3, 1/3, 1.5, 41/6]`. The redundant pair gets credit because each word
matters in coalitions where its substitute is absent.

</details>

<details>
<summary>Solution</summary>

```python
def token_normalize_coalition_values(coalition_values, *, num_players):
    values = {frozenset(key): float(value) for key, value in coalition_values.items()}
    expected = set(token_all_coalitions(num_players))
    missing, extra = expected - set(values), set(values) - expected
    if missing or extra:
        raise ValueError(
            f"coalition table must be complete: missing={len(missing)}, extra={len(extra)}."
        )
    return values

def token_exact_shapley_values(coalition_values, *, num_players):
    values = token_normalize_coalition_values(coalition_values, num_players=num_players)
    result = t.zeros(num_players, dtype=t.float64)
    denominator = math.factorial(num_players)
    for player in range(num_players):
        others = [i for i in range(num_players) if i != player]
        for size in range(num_players):
            weight = math.factorial(size) * math.factorial(num_players-size-1) / denominator
            for members in itertools.combinations(others, size):
                coalition = frozenset(members)
                result[player] += weight * (
                    values[coalition | {player}] - values[coalition]
                )
    return result

def exact_token_shapley_values(tokens, score_fn, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    values = token_coalition_values(token_tuple, score_fn, mask_token=mask_token)
    return token_exact_shapley_values(values, num_players=len(token_tuple))
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def token_normalize_coalition_values(coalition_values, *, num_players):
#     raise NotImplementedError()

# def token_exact_shapley_values(coalition_values, *, num_players):
#     raise NotImplementedError()

# def exact_token_shapley_values(tokens, score_fn, *, mask_token=MASK_TOKEN):
#     raise NotImplementedError()
# if MAIN:

#     token_tests.test_exact_shapley_recovers_known_token_roles(
#         token_exact_shapley_values, token_coalition_values, structured_token_score
#     )

# END EXERCISE
# SOLUTION
def token_normalize_coalition_values(coalition_values, *, num_players):
    values = {frozenset(key): float(value) for key, value in coalition_values.items()}
    expected = set(token_all_coalitions(num_players))
    missing, extra = expected - set(values), set(values) - expected
    if missing or extra:
        raise ValueError(
            f"coalition table must be complete: missing={len(missing)}, extra={len(extra)}."
        )
    return values

def token_exact_shapley_values(coalition_values, *, num_players):
    values = token_normalize_coalition_values(coalition_values, num_players=num_players)
    result = t.zeros(num_players, dtype=t.float64)
    denominator = math.factorial(num_players)
    for player in range(num_players):
        others = [i for i in range(num_players) if i != player]
        for size in range(num_players):
            weight = math.factorial(size) * math.factorial(num_players-size-1) / denominator
            for members in itertools.combinations(others, size):
                coalition = frozenset(members)
                result[player] += weight * (
                    values[coalition | {player}] - values[coalition]
                )
    return result

def exact_token_shapley_values(tokens, score_fn, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    values = token_coalition_values(token_tuple, score_fn, mask_token=mask_token)
    return token_exact_shapley_values(values, num_players=len(token_tuple))
# HIDE
if MAIN:

    token_tests.test_exact_shapley_recovers_known_token_roles(
        token_exact_shapley_values, token_coalition_values, structured_token_score
    )

# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 - estimate TokenSHAP from random orderings

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Sample player permutations, record each token's marginal contribution when it enters, and average.
Every ordering must telescope from the masked score to the full score.

<details>
<summary>Help - derive the invariant</summary>

Walk through one random ordering from the empty coalition. Each player receives the score jump at
the moment it enters.

</details>

<details>
<summary>Common bug</summary>

Resampling a fresh coalition for each player destroys the telescoping path and can violate
efficiency.

</details>

<details>
<summary>Expected output</summary>

```text
All tests in `test_sampled_shapley_matches_exact_and_is_seeded` passed!
```

</details>

<details>
<summary>Interpretation</summary>

Monte Carlo sampling is unbiased for this estimator, but a single seed can still be visibly wrong at
a small budget.

</details>

<details>
<summary>Solution</summary>

```python
def sampled_permutation_shapley_values(
    coalition_values, *, num_players, num_samples, seed=0
):
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    values = token_normalize_coalition_values(coalition_values, num_players=num_players)
    rng = random.Random(seed)
    totals = t.zeros(num_players, dtype=t.float64)
    players = tuple(range(num_players))
    for _ in range(num_samples):
        coalition = frozenset()
        for player in rng.sample(players, k=num_players):
            with_player = coalition | {player}
            totals[player] += values[with_player] - values[coalition]
            coalition = with_player
    return totals / num_samples
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def sampled_permutation_shapley_values(
#     coalition_values, *, num_players, num_samples, seed=0
# ):
#     raise NotImplementedError()
# if MAIN:

#     token_tests.test_sampled_shapley_matches_exact_and_is_seeded(
#         sampled_permutation_shapley_values, token_coalition_values, structured_token_score
#     )

# END EXERCISE
# SOLUTION
def sampled_permutation_shapley_values(
    coalition_values, *, num_players, num_samples, seed=0
):
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    values = token_normalize_coalition_values(coalition_values, num_players=num_players)
    rng = random.Random(seed)
    totals = t.zeros(num_players, dtype=t.float64)
    players = tuple(range(num_players))
    for _ in range(num_samples):
        coalition = frozenset()
        for player in rng.sample(players, k=num_players):
            with_player = coalition | {player}
            totals[player] += values[with_player] - values[coalition]
            coalition = with_player
    return totals / num_samples
# HIDE
if MAIN:

    token_tests.test_sampled_shapley_matches_exact_and_is_seeded(
        sampled_permutation_shapley_values, token_coalition_values, structured_token_score
    )

# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 - construct local and position controls

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement full-prompt leave-one-out and a recency-only attribution normalized to the same total
score. A useful control may satisfy a superficial metric while failing semantics.

<details>
<summary>Help - derive the invariant</summary>

Leave-one-out is v(N)-v(N without {i}). The position control can use weights 1,...,n and normalize
them to the full-minus-mask delta.

</details>

<details>
<summary>Common bug</summary>

Treating leave-one-out values as an additive decomposition hides that their sum is 12 while the
score delta is 9.

</details>

<details>
<summary>Expected output</summary>

```text
All tests in `test_local_and_position_controls_fail_semantically` passed!
```

</details>

<details>
<summary>Interpretation</summary>

Leave-one-out assigns both redundant words zero and double-counts interactions. The recency control
satisfies efficiency yet credits the distractor.

</details>

<details>
<summary>Solution</summary>

```python
def leave_one_out_values(tokens, score_fn, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    full_score = float(score_fn(token_tuple))
    result = []
    for player in range(len(token_tuple)):
        kept = frozenset(i for i in range(len(token_tuple)) if i != player)
        result.append(full_score - score_fn(mask_tokens(token_tuple, kept, mask_token=mask_token)))
    return t.tensor(result, dtype=t.float64)

def recency_position_control(total_delta, num_players):
    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    weights = t.arange(1, num_players + 1, dtype=t.float64)
    return float(total_delta) * weights / weights.sum()
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def leave_one_out_values(tokens, score_fn, *, mask_token=MASK_TOKEN):
#     raise NotImplementedError()

# def recency_position_control(total_delta, num_players):
#     raise NotImplementedError()
# if MAIN:

#     token_tests.test_local_and_position_controls_fail_semantically(
#         leave_one_out_values, recency_position_control, structured_token_score
#     )

# END EXERCISE
# SOLUTION
def leave_one_out_values(tokens, score_fn, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    full_score = float(score_fn(token_tuple))
    result = []
    for player in range(len(token_tuple)):
        kept = frozenset(i for i in range(len(token_tuple)) if i != player)
        result.append(full_score - score_fn(mask_tokens(token_tuple, kept, mask_token=mask_token)))
    return t.tensor(result, dtype=t.float64)

def recency_position_control(total_delta, num_players):
    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    weights = t.arange(1, num_players + 1, dtype=t.float64)
    return float(total_delta) * weights / weights.sum()
# HIDE
if MAIN:

    token_tests.test_local_and_position_controls_fail_semantically(
        leave_one_out_values, recency_position_control, structured_token_score
    )

# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 - separate redundancy from synergy

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement a context-specific finite second difference. The approve/allow pair has `-2` redundancy
when transfer and urgency are present; urgent/transfer has `+3` synergy from the empty context.

<details>
<summary>Help - derive the invariant</summary>

Use v(S union {i,j}) - v(S union {i}) - v(S union {j}) + v(S). The sign distinguishes local synergy
from redundancy.

</details>

<details>
<summary>Common bug</summary>

Computing v(S+i+j)-v(S) mixes main effects into the interaction.

</details>

<details>
<summary>Expected output</summary>

```text
All tests in `test_pair_differences_reveal_redundancy_and_synergy` passed!
```

</details>

<details>
<summary>Interpretation</summary>

A token's first-order credit can contain both main effects and shared interaction credit. Pair
diagnostics explain why the methods disagree.

</details>

<details>
<summary>Solution</summary>

```python
def discrete_pair_interaction(
    coalition_values, pair, *, context=frozenset(), num_players
):
    i, j = pair
    if i == j or not {i, j}.issubset(range(num_players)):
        raise ValueError("pair must contain two distinct valid players.")
    base = frozenset(context)
    if base & {i, j}:
        raise ValueError("context must exclude both members of the pair.")
    values = token_normalize_coalition_values(coalition_values, num_players=num_players)
    return (
        values[base | {i, j}] - values[base | {i}]
        - values[base | {j}] + values[base]
    )
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def discrete_pair_interaction(
#     coalition_values, pair, *, context=frozenset(), num_players
# ):
#     raise NotImplementedError()
# if MAIN:

#     token_tests.test_pair_differences_reveal_redundancy_and_synergy(
#         discrete_pair_interaction, token_coalition_values, structured_token_score
#     )

# END EXERCISE
# SOLUTION
def discrete_pair_interaction(
    coalition_values, pair, *, context=frozenset(), num_players
):
    i, j = pair
    if i == j or not {i, j}.issubset(range(num_players)):
        raise ValueError("pair must contain two distinct valid players.")
    base = frozenset(context)
    if base & {i, j}:
        raise ValueError("context must exclude both members of the pair.")
    values = token_normalize_coalition_values(coalition_values, num_players=num_players)
    return (
        values[base | {i, j}] - values[base | {i}]
        - values[base | {j}] + values[base]
    )
# HIDE
if MAIN:

    token_tests.test_pair_differences_reveal_redundancy_and_synergy(
        discrete_pair_interaction, token_coalition_values, structured_token_score
    )

# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 - change the player set for subword tokens

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Split `transfer` into `trans` and `##fer`, requiring both pieces. Then implement grouped coalitions
so the two pieces can act as one semantic player.

<details>
<summary>Help - derive the invariant</summary>

A grouped coalition keeps either every position in a group or none of them. Validate that groups
partition all positions exactly once.

</details>

<details>
<summary>Common bug</summary>

Summing subword attributions after the fact is not generally equal to making the whole word one
player.

</details>

<details>
<summary>Expected output</summary>

```text
All tests in `test_grouped_players_expose_tokenization_dependence` passed!
```

</details>

<details>
<summary>Interpretation</summary>

The two subword credits sum to `46/6`, while the grouped concept receives `41/6`. Shapley grouping
need not equal post-hoc summation when interactions are present.

</details>

<details>
<summary>Solution</summary>

```python
def split_token_score(tokens, *, redundant_mode="or"):
    present = set(tokens)
    rebuilt = list(tokens)
    if "trans" in present and "##fer" in present:
        rebuilt.append("transfer")
    return structured_token_score(rebuilt, redundant_mode=redundant_mode)

def grouped_coalition_values(tokens, groups, score_fn, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    normalized = tuple(frozenset(group) for group in groups)
    flattened = [position for group in normalized for position in group]
    if sorted(flattened) != list(range(len(token_tuple))):
        raise ValueError("groups must partition every token position exactly once.")
    values = {}
    for coalition in token_all_coalitions(len(normalized)):
        kept = (
            frozenset().union(*(normalized[i] for i in coalition))
            if coalition else frozenset()
        )
        values[coalition] = float(score_fn(mask_tokens(token_tuple, kept, mask_token=mask_token)))
    return values
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def split_token_score(tokens, *, redundant_mode="or"):
#     raise NotImplementedError()

# def grouped_coalition_values(tokens, groups, score_fn, *, mask_token=MASK_TOKEN):
#     raise NotImplementedError()
# if MAIN:

#     token_tests.test_grouped_players_expose_tokenization_dependence(
#         grouped_coalition_values,
#         token_exact_shapley_values,
#         token_coalition_values,
#         split_token_score,
#     )

# END EXERCISE
# SOLUTION
def split_token_score(tokens, *, redundant_mode="or"):
    present = set(tokens)
    rebuilt = list(tokens)
    if "trans" in present and "##fer" in present:
        rebuilt.append("transfer")
    return structured_token_score(rebuilt, redundant_mode=redundant_mode)

def grouped_coalition_values(tokens, groups, score_fn, *, mask_token=MASK_TOKEN):
    token_tuple = tuple(tokens)
    normalized = tuple(frozenset(group) for group in groups)
    flattened = [position for group in normalized for position in group]
    if sorted(flattened) != list(range(len(token_tuple))):
        raise ValueError("groups must partition every token position exactly once.")
    values = {}
    for coalition in token_all_coalitions(len(normalized)):
        kept = (
            frozenset().union(*(normalized[i] for i in coalition))
            if coalition else frozenset()
        )
        values[coalition] = float(score_fn(mask_tokens(token_tuple, kept, mask_token=mask_token)))
    return values
# HIDE
if MAIN:

    token_tests.test_grouped_players_expose_tokenization_dependence(
        grouped_coalition_values,
        token_exact_shapley_values,
        token_coalition_values,
        split_token_score,
    )

# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 - audit a perfectly correlated token pair

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Compare an OR redundancy game with an AND synergy game when `approve` and `allow` are observed only
together. Measure agreement on support, disagreement off manifold, and attribution disagreement.

<details>
<summary>Help - derive the invariant</summary>

Observed support contains coalitions where the pair is jointly present or jointly absent.
Single-member coalitions are off manifold.

</details>

<details>
<summary>Common bug</summary>

Agreement on correlated observations does not imply agreement on masked single-token
counterfactuals.

</details>

<details>
<summary>Expected output</summary>

```text
All tests in `test_correlated_support_does_not_identify_attribution` passed!
```

</details>

<details>
<summary>Interpretation</summary>

Identical observed behavior can support different Shapley explanations because coalition masking
queries counterfactuals absent from the data.

</details>

<details>
<summary>Solution</summary>

```python
def correlated_pair_audit(
    tokens, redundancy_score_fn, synergy_score_fn, *, pair, mask_token=MASK_TOKEN
):
    token_tuple = tuple(tokens)
    red = token_coalition_values(token_tuple, redundancy_score_fn, mask_token=mask_token)
    syn = token_coalition_values(token_tuple, synergy_score_fn, mask_token=mask_token)
    i, j = pair
    observed = [c for c in token_all_coalitions(len(token_tuple)) if (i in c) == (j in c)]
    off_manifold = [c for c in token_all_coalitions(len(token_tuple)) if (i in c) != (j in c)]
    observed_diff = max(abs(red[c] - syn[c]) for c in observed)
    off_diff = max(abs(red[c] - syn[c]) for c in off_manifold)
    red_phi = token_exact_shapley_values(red, num_players=len(token_tuple))
    syn_phi = token_exact_shapley_values(syn, num_players=len(token_tuple))
    attr_diff = float((red_phi - syn_phi).abs().max())
    return CorrelatedPairAudit(
        observed_diff, off_diff, red_phi, syn_phi, attr_diff,
        observed_diff > 0.0 or attr_diff == 0.0,
    )
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def correlated_pair_audit(
#     tokens, redundancy_score_fn, synergy_score_fn, *, pair, mask_token=MASK_TOKEN
# ):
#     raise NotImplementedError()
# if MAIN:

#     token_tests.test_correlated_support_does_not_identify_attribution(
#         correlated_pair_audit, structured_token_score
#     )

# END EXERCISE
# SOLUTION
def correlated_pair_audit(
    tokens, redundancy_score_fn, synergy_score_fn, *, pair, mask_token=MASK_TOKEN
):
    token_tuple = tuple(tokens)
    red = token_coalition_values(token_tuple, redundancy_score_fn, mask_token=mask_token)
    syn = token_coalition_values(token_tuple, synergy_score_fn, mask_token=mask_token)
    i, j = pair
    observed = [c for c in token_all_coalitions(len(token_tuple)) if (i in c) == (j in c)]
    off_manifold = [c for c in token_all_coalitions(len(token_tuple)) if (i in c) != (j in c)]
    observed_diff = max(abs(red[c] - syn[c]) for c in observed)
    off_diff = max(abs(red[c] - syn[c]) for c in off_manifold)
    red_phi = token_exact_shapley_values(red, num_players=len(token_tuple))
    syn_phi = token_exact_shapley_values(syn, num_players=len(token_tuple))
    attr_diff = float((red_phi - syn_phi).abs().max())
    return CorrelatedPairAudit(
        observed_diff, off_diff, red_phi, syn_phi, attr_diff,
        observed_diff > 0.0 or attr_diff == 0.0,
    )
# HIDE
if MAIN:

    token_tests.test_correlated_support_does_not_identify_attribution(
        correlated_pair_audit, structured_token_score
    )

# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 - measure convergence over budgets and seeds

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Return mean and 90th-percentile maximum absolute error for each permutation budget. Then shuffle
values within equal-size mask buckets: this preserves both endpoints and each bucket's score
distribution while destroying token semantics.

<details>
<summary>Help - derive the invariant</summary>

For each budget, run all seeds against the exact vector. Aggregate maximum absolute error, not just
the top-token identity.

</details>

<details>
<summary>Common bug</summary>

Reporting one seed can turn a lucky estimate into a false convergence claim.

</details>

<details>
<summary>Expected output</summary>

```text
All tests in `test_sampling_convergence_reports_seed_distribution` passed!
All tests in `test_random_token_and_shuffled_value_controls_fail` passed!
```

</details>

<details>
<summary>Interpretation</summary>

At 1024 samples the mean maximum error is about `0.0539`; at 4 samples it is about `0.9521`. The
random token receives zero, while the shuffled game stays semantically wrong even with 4096 samples.

</details>

<details>
<summary>Solution</summary>

```python
def shuffle_coalition_values_within_sizes(
    coalition_values, *, num_players, seed=0
):
    values = token_normalize_coalition_values(coalition_values, num_players=num_players)
    rng = random.Random(seed)
    shuffled = {}
    for size in range(num_players + 1):
        coalitions = [c for c in token_all_coalitions(num_players) if len(c) == size]
        bucket = [values[c] for c in coalitions]
        rng.shuffle(bucket)
        shuffled.update(zip(coalitions, bucket, strict=True))
    return shuffled

def sampling_convergence(
    coalition_values, *, num_players, budgets, seeds, reference_values=None
):
    if not budgets or not seeds:
        raise ValueError("budgets and seeds must be nonempty.")
    exact = (
        token_exact_shapley_values(coalition_values, num_players=num_players)
        if reference_values is None
        else t.as_tensor(reference_values, dtype=t.float64)
    )
    if exact.shape != (num_players,):
        raise ValueError(f"reference_values must have shape ({num_players},).")
    rows = []
    for budget in budgets:
        errors = t.tensor([
            float((sampled_permutation_shapley_values(
                coalition_values,
                num_players=num_players,
                num_samples=int(budget),
                seed=int(seed),
            ) - exact).abs().max())
            for seed in seeds
        ], dtype=t.float64)
        rows.append({
            "budget": int(budget),
            "mean_max_abs_error": float(errors.mean()),
            "p90_max_abs_error": float(t.quantile(errors, 0.9)),
        })
    return rows
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def shuffle_coalition_values_within_sizes(
#     coalition_values, *, num_players, seed=0
# ):
#     raise NotImplementedError()

# def sampling_convergence(
#     coalition_values, *, num_players, budgets, seeds, reference_values=None
# ):
#     raise NotImplementedError()
# if MAIN:

#     token_tests.test_sampling_convergence_reports_seed_distribution(
#         sampling_convergence, token_coalition_values, structured_token_score
#     )
# if MAIN:
#     token_tests.test_random_token_and_shuffled_value_controls_fail(
#         shuffle_coalition_values_within_sizes,
#         token_exact_shapley_values,
#         exact_token_shapley_values,
#         sampling_convergence,
#         token_coalition_values,
#         structured_token_score,
#     )

# END EXERCISE
# SOLUTION
def shuffle_coalition_values_within_sizes(
    coalition_values, *, num_players, seed=0
):
    values = token_normalize_coalition_values(coalition_values, num_players=num_players)
    rng = random.Random(seed)
    shuffled = {}
    for size in range(num_players + 1):
        coalitions = [c for c in token_all_coalitions(num_players) if len(c) == size]
        bucket = [values[c] for c in coalitions]
        rng.shuffle(bucket)
        shuffled.update(zip(coalitions, bucket, strict=True))
    return shuffled

def sampling_convergence(
    coalition_values, *, num_players, budgets, seeds, reference_values=None
):
    if not budgets or not seeds:
        raise ValueError("budgets and seeds must be nonempty.")
    exact = (
        token_exact_shapley_values(coalition_values, num_players=num_players)
        if reference_values is None
        else t.as_tensor(reference_values, dtype=t.float64)
    )
    if exact.shape != (num_players,):
        raise ValueError(f"reference_values must have shape ({num_players},).")
    rows = []
    for budget in budgets:
        errors = t.tensor([
            float((sampled_permutation_shapley_values(
                coalition_values,
                num_players=num_players,
                num_samples=int(budget),
                seed=int(seed),
            ) - exact).abs().max())
            for seed in seeds
        ], dtype=t.float64)
        rows.append({
            "budget": int(budget),
            "mean_max_abs_error": float(errors.mean()),
            "p90_max_abs_error": float(t.quantile(errors, 0.9)),
        })
    return rows
# HIDE
if MAIN:

    token_tests.test_sampling_convergence_reports_seed_distribution(
        sampling_convergence, token_coalition_values, structured_token_score
    )

# END HIDE
# HIDE
if MAIN:
    token_tests.test_random_token_and_shuffled_value_controls_fail(
        shuffle_coalition_values_within_sizes,
        token_exact_shapley_values,
        exact_token_shapley_values,
        sampling_convergence,
        token_coalition_values,
        structured_token_score,
    )

# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result - fair global credit and visibly failing controls

The first panel compares three explanations of the same score. Exact Shapley is the only one that
gives both redundant words nonzero credit without double-counting the total. The deletion panel
makes the failure concrete. The remaining panels show convergence to the exact oracle, a
random-token negative control, a value-shuffling negative control, and player-definition dependence.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

if MAIN:
    values = token_coalition_values(TOKENS, structured_token_score)
if MAIN:
    exact = token_exact_shapley_values(values, num_players=len(TOKENS))
if MAIN:
    loo = leave_one_out_values(TOKENS, structured_token_score)
if MAIN:
    position = recency_position_control(9.0, len(TOKENS))
if MAIN:
    convergence = pd.DataFrame(sampling_convergence(
        values,
        num_players=len(TOKENS),
        budgets=(4, 16, 64, 256, 1024),
        seeds=tuple(range(40)),
    ))
if MAIN:
    random_exact = exact_token_shapley_values(RANDOM_CONTROL_TOKENS, structured_token_score)
if MAIN:
    shuffled_values = shuffle_coalition_values_within_sizes(
        values, num_players=len(TOKENS), seed=11
    )
if MAIN:
    shuffled_exact = token_exact_shapley_values(shuffled_values, num_players=len(TOKENS))
if MAIN:
    shuffled_convergence = pd.DataFrame(sampling_convergence(
        shuffled_values,
        num_players=len(TOKENS),
        budgets=(4, 16, 64, 256, 1024),
        seeds=tuple(range(40)),
        reference_values=exact,
    ))
if MAIN:

    deletions = {
        "full": structured_token_score(TOKENS),
        "drop transfer": structured_token_score(mask_tokens(TOKENS, {0, 1, 2, 3})),
        "drop urgent": structured_token_score(mask_tokens(TOKENS, {0, 1, 2, 4})),
        "drop approve": structured_token_score(mask_tokens(TOKENS, {0, 2, 3, 4})),
        "drop allow": structured_token_score(mask_tokens(TOKENS, {0, 1, 3, 4})),
        "drop both": structured_token_score(mask_tokens(TOKENS, {0, 3, 4})),
    }
if MAIN:

    split_values = token_coalition_values(SPLIT_TOKENS, split_token_score)
if MAIN:
    split_phi = token_exact_shapley_values(split_values, num_players=len(SPLIT_TOKENS))
groups = ((0,), (1,), (2,), (3,), (4, 5))
if MAIN:
    grouped_values = grouped_coalition_values(SPLIT_TOKENS, groups, split_token_score)
if MAIN:
    grouped_phi = token_exact_shapley_values(grouped_values, num_players=len(groups))
if MAIN:

    token_fig, token_axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
if MAIN:
    x = t.arange(len(TOKENS)).numpy()
width = 0.25
if MAIN:
    token_axes[0, 0].bar(x-width, exact.numpy(), width, label="exact Shapley", color="#0f766e")
if MAIN:
    token_axes[0, 0].bar(x, loo.numpy(), width, label="leave-one-out", color="#dc2626")
if MAIN:
    token_axes[0, 0].bar(x+width, position.numpy(), width, label="position control", color="#64748b")
if MAIN:
    token_axes[0, 0].axhline(0, color="black", linewidth=0.8)
if MAIN:
    token_axes[0, 0].set_xticks(x, TOKENS, rotation=22, ha="right")
if MAIN:
    token_axes[0, 0].set_ylabel("attribution")
if MAIN:
    token_axes[0, 0].set_title("A. Same prompt, incompatible explanations")
if MAIN:
    token_axes[0, 0].legend(frameon=False)
if MAIN:

    token_axes[0, 1].barh(list(deletions), list(deletions.values()), color=[
        "#0f766e", "#dc2626", "#f59e0b", "#64748b", "#64748b", "#7c3aed"
    ])
if MAIN:
    token_axes[0, 1].set_xlabel("score after deletion")
if MAIN:
    token_axes[0, 1].set_title("B. Redundancy defeats one-token deletion")
if MAIN:
    token_axes[0, 1].set_xlim(0, 9.8)
if MAIN:

    token_axes[0, 2].plot(
        convergence["budget"], convergence["mean_max_abs_error"],
        marker="o", label="mean over 40 seeds", color="#0f766e"
    )
if MAIN:
    token_axes[0, 2].plot(
        convergence["budget"], convergence["p90_max_abs_error"],
        marker="s", label="90th percentile", color="#dc2626"
    )
if MAIN:
    token_axes[0, 2].set_xscale("log", base=2)
if MAIN:
    token_axes[0, 2].set_xlabel("sampled permutations")
if MAIN:
    token_axes[0, 2].set_ylabel("max absolute error")
if MAIN:
    token_axes[0, 2].set_title("C. TokenSHAP sampling needs a budget")
if MAIN:
    token_axes[0, 2].legend(frameon=False)
if MAIN:

    random_x = t.arange(len(RANDOM_CONTROL_TOKENS)).numpy()
if MAIN:
    token_axes[1, 0].bar(random_x, random_exact.numpy(), color=[
        "#64748b", "#0f766e", "#0f766e", "#64748b", "#f59e0b"
    ])
if MAIN:
    token_axes[1, 0].set_xticks(random_x, RANDOM_CONTROL_TOKENS, rotation=22, ha="right")
if MAIN:
    token_axes[1, 0].set_ylabel("exact attribution")
if MAIN:
    token_axes[1, 0].set_title("D. Random semantic token gets zero")
if MAIN:

    token_axes[1, 1].plot(
        shuffled_convergence["budget"], shuffled_convergence["mean_max_abs_error"],
        marker="o", label="mean over 40 seeds", color="#7c3aed"
    )
if MAIN:
    token_axes[1, 1].plot(
        shuffled_convergence["budget"], shuffled_convergence["p90_max_abs_error"],
        marker="s", label="90th percentile", color="#dc2626"
    )
if MAIN:
    token_axes[1, 1].axhline(
        float((shuffled_exact-exact).abs().max()), color="#111827", linestyle="--",
        label="exact shuffled error"
    )
if MAIN:
    token_axes[1, 1].set_xscale("log", base=2)
if MAIN:
    token_axes[1, 1].set_xlabel("sampled permutations")
if MAIN:
    token_axes[1, 1].set_ylabel("max error vs true game")
if MAIN:
    token_axes[1, 1].set_title("E. Sampling cannot repair shuffled values")
if MAIN:
    token_axes[1, 1].legend(frameon=False)
if MAIN:

    tokenization_rows = {
        "word player": float(grouped_phi[-1]),
        "trans": float(split_phi[-2]),
        "##fer": float(split_phi[-1]),
        "subword sum": float(split_phi[-2:].sum()),
    }
if MAIN:
    token_axes[1, 2].bar(list(tokenization_rows), list(tokenization_rows.values()), color=[
        "#0f766e", "#f59e0b", "#f59e0b", "#7c3aed"
    ])
if MAIN:
    token_axes[1, 2].set_ylabel("credit assigned to transfer concept")
if MAIN:
    token_axes[1, 2].set_title("F. Attribution changes with player granularity")
if MAIN:
    token_axes[1, 2].tick_params(axis="x", rotation=18)
if MAIN:

    figure_path.parent.mkdir(parents=True, exist_ok=True)
if MAIN:
    token_fig.savefig(figure_path, dpi=180, bbox_inches="tight")
if MAIN:
    plt.show()
if MAIN:

    display(pd.DataFrame({
        "token": TOKENS,
        "exact_shapley": exact.tolist(),
        "leave_one_out": loo.tolist(),
        "position_control": position.tolist(),
    }).round(4))
if MAIN:
    print(f"Full-minus-mask score: 9.0 | Shapley sum: {exact.sum():.1f} | LOO sum: {loo.sum():.1f}")
if MAIN:
    print(convergence.round(4).to_string(index=False))
if MAIN:
    print(
        "Random-token vector:", random_exact.tolist(),
        "\nShuffled exact vector:", shuffled_exact.tolist(),
        "\nShuffled semantic max error:", float((shuffled_exact-exact).abs().max()),
    )


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Interpretation - what is established?</summary>

<img src="../../exercises/part7_token_region_shap/media/tokenshap_exact_signature.png" width="960">

Exact Shapley assigns `0` to `Please`, `0.3333` to each redundant word, `1.5` to `urgent`, and
`6.8333` to the necessary `transfer` token, summing exactly to `9`. Leave-one-out misses both
redundant words and sums to `12`, because it double-counts the transfer interactions. The position
control sums to `9` but invents `0.6` credit for the distractor. At 1024 permutations the mean
maximum error over 40 seeds is about `0.0539` and the 90th percentile is about `0.0904`. These are
properties of this declared masked game, not intrinsic facts about the words.

Replacing `urgent` by random token `banana` gives it exactly `0` credit and lowers the score from
`9` to `6`. Shuffling values within coalition sizes preserves the empty/full endpoints but moves the
exact attribution to `[2.0833, 2.4167, 1.5, 1.8333, 1.1667]`, a maximum semantic error of `5.6667`.
Sampling converges to that wrong vector, not to the true game.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself

Change the three payoff terms, sampling budget, or seed. Before running the cell, predict which
tokens move and whether leave-one-out still violates efficiency. Setting the redundant payoff to
zero should make `approve` and `allow` disappear from exact Shapley.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

PLAY_BASE = 4.0
PLAY_REDUNDANT = 2.0
PLAY_URGENCY = 3.0
PLAY_SAMPLES = 128
PLAY_SEED = 11

def play_score(tokens):
    present = set(tokens)
    return float(("transfer" in present) * (
        PLAY_BASE
        + PLAY_REDUNDANT * (("approve" in present) or ("allow" in present))
        + PLAY_URGENCY * ("urgent" in present)
    ))
if MAIN:

    play_values = token_coalition_values(TOKENS, play_score)
if MAIN:
    play_exact = token_exact_shapley_values(play_values, num_players=len(TOKENS))
if MAIN:
    play_sampled = sampled_permutation_shapley_values(
        play_values,
        num_players=len(TOKENS),
        num_samples=PLAY_SAMPLES,
        seed=PLAY_SEED,
    )
if MAIN:
    display(pd.DataFrame({
        "token": TOKENS,
        "exact": play_exact.tolist(),
        "sampled": play_sampled.tolist(),
        "absolute_error": (play_exact-play_sampled).abs().tolist(),
    }).round(4))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Bonus anomaly hunt - identical observations, different explanations

Suppose `approve` and `allow` are perfectly correlated in the data: they are always both present or
both absent. An OR game (redundancy) and an AND game (synergy) then agree on every observed
coalition. They disagree only on single-word coalitions created by masking. If the resulting Shapley
vectors differ, the data did not identify the explanation; the masking rule supplied the answer.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

if MAIN:
    correlation_audit = correlated_pair_audit(
        TOKENS,
        lambda tokens: structured_token_score(tokens, redundant_mode="or"),
        lambda tokens: structured_token_score(tokens, redundant_mode="and"),
        pair=(1, 2),
    )
if MAIN:
    display(pd.DataFrame({
        "token": TOKENS,
        "OR redundancy": correlation_audit.redundancy_shapley.tolist(),
        "AND synergy": correlation_audit.synergy_shapley.tolist(),
        "difference": (
            correlation_audit.synergy_shapley-correlation_audit.redundancy_shapley
        ).tolist(),
    }).round(4))
if MAIN:
    print(
        "max difference on observed support:", correlation_audit.observed_max_abs_difference,
        "\nmax difference off manifold:", correlation_audit.off_manifold_max_abs_difference,
        "\nmax attribution difference:", correlation_audit.attribution_max_abs_difference,
        "\nidentified from observed support:", correlation_audit.identified_from_observed_support,
    )


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Interpretation - why this is not a Shapley bug</summary>

The two games differ by `0` on every observed coalition but by as much as `2` off manifold. Their
token attributions differ by `2/3`. Shapley is exact for whichever value function you provide; it
cannot decide whether a masked, grammatically damaged prompt should behave like OR or AND. For real
models, report the masking operator, score, tokenizer, grouping, and sensitivity to plausible
alternatives.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

token_reference_MAIN = False
if token_reference_MAIN:
    # %%
    """Reference solutions for [16.4] TokenSHAP and TokenShapley."""


import itertools
import math
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch as t

token_reference_chapter = "chapter16_shapley_attribution_baselines"
if token_reference_MAIN:
    token_reference_root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / token_reference_chapter).exists())
if token_reference_MAIN:
    if str(token_reference_root_dir) not in sys.path:
        sys.path.append(str(token_reference_root_dir))

token_reference_MAIN = False
token_reference_MASK_TOKEN = "[MASK]"
token_reference_LAB_TOKENS = ("Please", "approve", "allow", "urgent", "transfer")
token_reference_RANDOM_CONTROL_TOKENS = ("Please", "approve", "allow", "banana", "transfer")
token_reference_SPLIT_TOKENS = ("Please", "approve", "allow", "urgent", "trans", "##fer")


Coalition = frozenset[int]


@dataclass(frozen=True)
class token_reference_TokenShapleySamplingReport:
    tokens: tuple[str, ...]
    exact_values: t.Tensor
    sampled_values: t.Tensor
    max_abs_error: float
    top_token: str
    sampled_top_token: str
    rank_matches: bool
    approximates_exact: bool


@dataclass(frozen=True)
class token_reference_TokenBaselineReport:
    full_score: float
    baseline_score: float
    total_delta: float
    shapley_sum: float
    efficiency_error: float
    satisfies_efficiency: bool


@dataclass(frozen=True)
class token_reference_CorrelatedPairAudit:
    observed_max_abs_difference: float
    off_manifold_max_abs_difference: float
    redundancy_shapley: t.Tensor
    synergy_shapley: t.Tensor
    attribution_max_abs_difference: float
    identified_from_observed_support: bool


def token_reference_all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    """Enumerate the powerset in increasing coalition-size order."""
    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    players = range(num_players)
    return tuple(
        frozenset(group)
        for size in range(num_players + 1)
        for group in itertools.combinations(players, size)
    )


def token_reference_mask_tokens(
    tokens: Sequence[str],
    coalition: Coalition | Sequence[int],
    *,
    mask_token: str = token_reference_MASK_TOKEN,
) -> tuple[str, ...]:
    """Keep coalition members and mask every other token position."""
    token_tuple = tuple(tokens)
    if not token_tuple:
        raise ValueError("tokens must be nonempty.")
    keep = frozenset(coalition)
    if not keep.issubset(range(len(token_tuple))):
        raise ValueError("coalition contains an out-of-range token position.")
    return tuple(token if index in keep else mask_token for index, token in enumerate(token_tuple))


def token_reference_structured_token_score(
    tokens: Sequence[str],
    *,
    redundant_mode: str = "or",
) -> float:
    """Exact game with a necessary token, a redundant pair, and an interaction."""
    if redundant_mode not in {"or", "and"}:
        raise ValueError("redundant_mode must be 'or' or 'and'.")
    present = set(tokens)
    transfer = "transfer" in present
    approve = "approve" in present
    allow = "allow" in present
    urgent = "urgent" in present
    redundant_gate = (approve or allow) if redundant_mode == "or" else (approve and allow)
    return float(transfer * (4.0 + 2.0 * redundant_gate + 3.0 * urgent))


def token_reference_split_token_score(tokens: Sequence[str], *, redundant_mode: str = "or") -> float:
    """Apply the same semantic rule when transfer is split into two required pieces."""
    present = set(tokens)
    rebuilt = list(tokens)
    if "trans" in present and "##fer" in present:
        rebuilt.append("transfer")
    return token_reference_structured_token_score(rebuilt, redundant_mode=redundant_mode)


def token_reference_token_coalition_values(
    tokens: Sequence[str],
    score_fn: Callable[[tuple[str, ...]], float],
    *,
    mask_token: str = token_reference_MASK_TOKEN,
) -> dict[Coalition, float]:
    """Evaluate a score on every position-preserving masked coalition."""
    token_tuple = tuple(tokens)
    if not token_tuple:
        raise ValueError("tokens must be nonempty.")
    return {
        coalition: float(score_fn(token_reference_mask_tokens(token_tuple, coalition, mask_token=mask_token)))
        for coalition in token_reference_all_coalitions(len(token_tuple))
    }


def token_reference_normalize_coalition_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> dict[Coalition, float]:
    """Normalize keys and require one value for every valid coalition."""
    values = {frozenset(key): float(value) for key, value in coalition_values.items()}
    expected = set(token_reference_all_coalitions(num_players))
    missing = expected - set(values)
    extra = set(values) - expected
    if missing or extra:
        raise ValueError(
            f"coalition table must be complete: missing={len(missing)}, extra={len(extra)}."
        )
    return values


def token_reference_exact_shapley_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> t.Tensor:
    """Compute exact Shapley values from a complete finite game."""
    values = token_reference_normalize_coalition_values(coalition_values, num_players=num_players)
    result = t.zeros(num_players, dtype=t.float64)
    denominator = math.factorial(num_players)
    for player in range(num_players):
        others = [index for index in range(num_players) if index != player]
        for size in range(num_players):
            weight = math.factorial(size) * math.factorial(num_players - size - 1) / denominator
            for members in itertools.combinations(others, size):
                coalition = frozenset(members)
                result[player] += weight * (values[coalition | {player}] - values[coalition])
    return result


def token_reference_exact_token_shapley_values(
    tokens: Sequence[str],
    score_fn: Callable[[tuple[str, ...]], float],
    *,
    mask_token: str = token_reference_MASK_TOKEN,
) -> t.Tensor:
    token_tuple = tuple(tokens)
    values = token_reference_token_coalition_values(token_tuple, score_fn, mask_token=mask_token)
    return token_reference_exact_shapley_values(values, num_players=len(token_tuple))


def token_reference_sampled_permutation_shapley_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    num_samples: int,
    seed: int = 0,
) -> t.Tensor:
    """Estimate Shapley values from marginal contributions along random orders."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    values = token_reference_normalize_coalition_values(coalition_values, num_players=num_players)
    rng = random.Random(seed)
    totals = t.zeros(num_players, dtype=t.float64)
    players = tuple(range(num_players))
    for _ in range(num_samples):
        coalition: Coalition = frozenset()
        for player in rng.sample(players, k=num_players):
            with_player = coalition | {player}
            totals[player] += values[with_player] - values[coalition]
            coalition = with_player
    return totals / num_samples


def token_reference_sampled_token_shapley_values(
    tokens: Sequence[str],
    score_fn: Callable[[tuple[str, ...]], float],
    *,
    mask_token: str = token_reference_MASK_TOKEN,
    num_samples: int = 256,
    seed: int = 0,
) -> t.Tensor:
    token_tuple = tuple(tokens)
    values = token_reference_token_coalition_values(token_tuple, score_fn, mask_token=mask_token)
    return token_reference_sampled_permutation_shapley_values(
        values, num_players=len(token_tuple), num_samples=num_samples, seed=seed
    )


def token_reference_shuffle_coalition_values_within_sizes(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    seed: int = 0,
) -> dict[Coalition, float]:
    """Shuffle values among equally sized masks while preserving both endpoints."""
    values = token_reference_normalize_coalition_values(coalition_values, num_players=num_players)
    rng = random.Random(seed)
    shuffled: dict[Coalition, float] = {}
    for size in range(num_players + 1):
        coalitions = [coalition for coalition in token_reference_all_coalitions(num_players) if len(coalition) == size]
        bucket = [values[coalition] for coalition in coalitions]
        rng.shuffle(bucket)
        shuffled.update(zip(coalitions, bucket, strict=True))
    return shuffled


def token_reference_leave_one_out_values(
    tokens: Sequence[str],
    score_fn: Callable[[tuple[str, ...]], float],
    *,
    mask_token: str = token_reference_MASK_TOKEN,
) -> t.Tensor:
    """Compute each token's local full-prompt deletion effect."""
    token_tuple = tuple(tokens)
    full_score = float(score_fn(token_tuple))
    result = []
    for player in range(len(token_tuple)):
        kept = frozenset(index for index in range(len(token_tuple)) if index != player)
        result.append(full_score - float(score_fn(token_reference_mask_tokens(token_tuple, kept, mask_token=mask_token))))
    return t.tensor(result, dtype=t.float64)


def token_reference_recency_position_control(total_delta: float, num_players: int) -> t.Tensor:
    """Allocate credit by position alone while still satisfying efficiency."""
    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    weights = t.arange(1, num_players + 1, dtype=t.float64)
    return float(total_delta) * weights / weights.sum()


def token_reference_discrete_pair_interaction(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    pair: tuple[int, int],
    *,
    context: Coalition | Sequence[int] = frozenset(),
    num_players: int,
) -> float:
    """Return a pair's finite second difference in one coalition context."""
    i, j = pair
    if i == j or not {i, j}.issubset(range(num_players)):
        raise ValueError("pair must contain two distinct valid players.")
    base = frozenset(context)
    if base & {i, j}:
        raise ValueError("context must exclude both members of the pair.")
    values = token_reference_normalize_coalition_values(coalition_values, num_players=num_players)
    return values[base | {i, j}] - values[base | {i}] - values[base | {j}] + values[base]


def token_reference_grouped_coalition_values(
    tokens: Sequence[str],
    groups: Sequence[Sequence[int]],
    score_fn: Callable[[tuple[str, ...]], float],
    *,
    mask_token: str = token_reference_MASK_TOKEN,
) -> dict[Coalition, float]:
    """Treat declared groups of token positions as the Shapley players."""
    token_tuple = tuple(tokens)
    normalized_groups = tuple(frozenset(group) for group in groups)
    flattened = [position for group in normalized_groups for position in group]
    if sorted(flattened) != list(range(len(token_tuple))):
        raise ValueError("groups must partition every token position exactly once.")
    values: dict[Coalition, float] = {}
    for coalition in token_reference_all_coalitions(len(normalized_groups)):
        kept = (
            frozenset().union(*(normalized_groups[index] for index in coalition))
            if coalition
            else frozenset()
        )
        values[coalition] = float(score_fn(token_reference_mask_tokens(token_tuple, kept, mask_token=mask_token)))
    return values


def token_reference_correlated_pair_audit(
    tokens: Sequence[str],
    redundancy_score_fn: Callable[[tuple[str, ...]], float],
    synergy_score_fn: Callable[[tuple[str, ...]], float],
    *,
    pair: tuple[int, int],
    mask_token: str = token_reference_MASK_TOKEN,
) -> token_reference_CorrelatedPairAudit:
    """Test whether correlated support identifies the off-manifold game."""
    token_tuple = tuple(tokens)
    redundancy_values = token_reference_token_coalition_values(token_tuple, redundancy_score_fn, mask_token=mask_token)
    synergy_values = token_reference_token_coalition_values(token_tuple, synergy_score_fn, mask_token=mask_token)
    i, j = pair
    observed = [c for c in token_reference_all_coalitions(len(token_tuple)) if (i in c) == (j in c)]
    off_manifold = [c for c in token_reference_all_coalitions(len(token_tuple)) if (i in c) != (j in c)]
    observed_difference = max(abs(redundancy_values[c] - synergy_values[c]) for c in observed)
    off_manifold_difference = max(abs(redundancy_values[c] - synergy_values[c]) for c in off_manifold)
    redundancy_shapley = token_reference_exact_shapley_values(redundancy_values, num_players=len(token_tuple))
    synergy_shapley = token_reference_exact_shapley_values(synergy_values, num_players=len(token_tuple))
    attribution_difference = float((redundancy_shapley - synergy_shapley).abs().max().item())
    return token_reference_CorrelatedPairAudit(
        observed_difference,
        off_manifold_difference,
        redundancy_shapley,
        synergy_shapley,
        attribution_difference,
        observed_difference > 0.0 or attribution_difference == 0.0,
    )


def token_reference_sampling_convergence(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    budgets: Sequence[int],
    seeds: Sequence[int],
    reference_values: t.Tensor | None = None,
) -> list[dict[str, float | int]]:
    """Summarize Monte Carlo maximum attribution error over seeds."""
    if not budgets or not seeds:
        raise ValueError("budgets and seeds must be nonempty.")
    exact = (
        token_reference_exact_shapley_values(coalition_values, num_players=num_players)
        if reference_values is None
        else t.as_tensor(reference_values, dtype=t.float64)
    )
    if exact.shape != (num_players,):
        raise ValueError(f"reference_values must have shape ({num_players},).")
    rows = []
    for budget in budgets:
        errors = t.tensor(
            [
                float(
                    (
                        token_reference_sampled_permutation_shapley_values(
                            coalition_values,
                            num_players=num_players,
                            num_samples=int(budget),
                            seed=int(seed),
                        )
                        - exact
                    ).abs().max().item()
                )
                for seed in seeds
            ],
            dtype=t.float64,
        )
        rows.append(
            {
                "budget": int(budget),
                "mean_max_abs_error": float(errors.mean().item()),
                "p90_max_abs_error": float(t.quantile(errors, 0.9).item()),
            }
        )
    return rows


def token_reference_token_baseline_report(
    tokens: Sequence[str],
    score_fn: Callable[[tuple[str, ...]], float],
    *,
    mask_token: str = token_reference_MASK_TOKEN,
    tolerance: float = 1e-9,
) -> token_reference_TokenBaselineReport:
    token_tuple = tuple(tokens)
    exact = token_reference_exact_token_shapley_values(token_tuple, score_fn, mask_token=mask_token)
    full_score = float(score_fn(token_tuple))
    baseline_score = float(score_fn(tuple(mask_token for _ in token_tuple)))
    total_delta = full_score - baseline_score
    shapley_sum = float(exact.sum().item())
    error = abs(shapley_sum - total_delta)
    return token_reference_TokenBaselineReport(full_score, baseline_score, total_delta, shapley_sum, error, error <= tolerance)


def token_reference_token_shapley_sampling_report(
    tokens: Sequence[str],
    score_fn: Callable[[tuple[str, ...]], float],
    *,
    mask_token: str = token_reference_MASK_TOKEN,
    num_samples: int = 256,
    seed: int = 0,
    tolerance: float = 0.15,
) -> token_reference_TokenShapleySamplingReport:
    token_tuple = tuple(tokens)
    exact = token_reference_exact_token_shapley_values(token_tuple, score_fn, mask_token=mask_token)
    sampled = token_reference_sampled_token_shapley_values(
        token_tuple, score_fn, mask_token=mask_token, num_samples=num_samples, seed=seed
    )
    max_error = float((exact - sampled).abs().max().item())
    top = int(exact.argmax().item())
    sampled_top = int(sampled.argmax().item())
    return token_reference_TokenShapleySamplingReport(
        token_tuple, exact, sampled, max_error, token_tuple[top], token_tuple[sampled_top],
        top == sampled_top, max_error <= tolerance,
    )


if token_reference_MAIN:
    token_reference_values = token_reference_token_coalition_values(token_reference_LAB_TOKENS, token_reference_structured_token_score)
    print(token_reference_exact_shapley_values(token_reference_values, num_players=len(token_reference_LAB_TOKENS)))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

token_reference = SimpleNamespace(
    TokenShapleySamplingReport=token_reference_TokenShapleySamplingReport,
    TokenBaselineReport=token_reference_TokenBaselineReport,
    CorrelatedPairAudit=token_reference_CorrelatedPairAudit,
    all_coalitions=token_reference_all_coalitions,
    mask_tokens=token_reference_mask_tokens,
    structured_token_score=token_reference_structured_token_score,
    split_token_score=token_reference_split_token_score,
    token_coalition_values=token_reference_token_coalition_values,
    normalize_coalition_values=token_reference_normalize_coalition_values,
    exact_shapley_values=token_reference_exact_shapley_values,
    exact_token_shapley_values=token_reference_exact_token_shapley_values,
    sampled_permutation_shapley_values=token_reference_sampled_permutation_shapley_values,
    sampled_token_shapley_values=token_reference_sampled_token_shapley_values,
    shuffle_coalition_values_within_sizes=token_reference_shuffle_coalition_values_within_sizes,
    leave_one_out_values=token_reference_leave_one_out_values,
    recency_position_control=token_reference_recency_position_control,
    discrete_pair_interaction=token_reference_discrete_pair_interaction,
    grouped_coalition_values=token_reference_grouped_coalition_values,
    correlated_pair_audit=token_reference_correlated_pair_audit,
    sampling_convergence=token_reference_sampling_convergence,
    token_baseline_report=token_reference_token_baseline_report,
    token_shapley_sampling_report=token_reference_token_shapley_sampling_report,
)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From this exact game to TokenSHAP

[TokenSHAP (Horovicz and Goldshmidt, NLP4Science
2024)](https://aclanthology.org/2024.nlp4science-1.1/) adapts Shapley attribution to prompt tokens
or substrings and uses Monte Carlo sampling because exact enumeration is exponential. The original
[SHAP paper (Lundberg and Lee, NeurIPS
2017)](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
explains the broader additive feature-attribution framework.

This notebook deliberately fixes a scalar score and an exact masking game. A real LLM study must
additionally justify whether it attributes a target-token logit, sequence log-probability, task
reward, response similarity, or another quantity. Those choices define different games.

## Limitations

- Exact enumeration costs `2**n` score evaluations; permutation sampling reduces cost but adds
variance, as the seed distribution shows.
- Mask tokens, deletion, infilling, and conditional sampling define different counterfactuals.
- Subword tokenization changes the player set; grouping is a scientific choice, not formatting.
- Perfectly correlated tokens leave off-manifold coalition values unidentified.
- Nothing here establishes faithful explanations for an LLM, generation behavior, or human reasoning.

A defensible real-model follow-up should preregister the score and masking rule, repeat the analysis
across tokenizers and groupings, include deletion/insertion faithfulness curves, and audit whether
sampled coalitions remain linguistically meaningful.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Modality and region games
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### [16.5] VLM Modality and Region SHAP

## Core Question

When the CLIP score for "a red square" rises, which counterfactual replacement supplied the
evidence?

**By the end of this notebook, you will have shown that exact Shapley attribution on a pinned CLIP
red-square score assigns more value to the target object than to background or OCR controls, while a
positive image-text interaction survives an explicit target-vs-distractor check.**

You will answer it twice: first on games where the answer is known exactly, then on all rendered
coalitions scored by a real pinned CLIP checkpoint.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Learning goals

You will:

- enumerate and validate complete finite coalition games;
- derive exact Shapley values from weighted marginal contributions;
- separate additive modality evidence from image-text interaction;
- render object, background, and OCR interventions you can inspect pixel by pixel;
- require efficiency, object-vs-control margin, and target-vs-distractor margin before accepting a result;
- state exactly what input-level Shapley does and does not reveal about a VLM mechanism.

## Cold Open: one score, several explanations

A high score for “a red square” might come from the red object, the word `RED`, a background
artifact, the caption, or an interaction among them. A heatmap cannot distinguish these stories by
appearance alone. We will define the players and every counterfactual image first, then let exact
Shapley average each player’s marginal effect over every context.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup

The token-position exercises run on CPU. The CLIP signature needs a CUDA GPU: the exercises take about 20 minutes, and scoring the cached CLIP coalitions takes under a minute.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
import itertools
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display

chapter = "chapter16_shapley_attribution_baselines"
if MAIN:
    region_root_dir = next(path for path in [Path.cwd(), *Path.cwd().parents] if (path / chapter).exists())
if MAIN:
    if str(region_root_dir) not in sys.path:
        sys.path.append(str(region_root_dir))

from chapter16_shapley_attribution_baselines.exercises.part5_vlm_modality_region_shap import tests as region_tests
if MAIN:


    assets_dir = region_root_dir / chapter / "exercises" / "part7_token_region_shap" / "media"
if MAIN:
    assets_dir.mkdir(parents=True, exist_ok=True)
Coalition = frozenset[int]
MAIN = __name__ == "__main__"
if MAIN:

    plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {
    "red": "#C73E3A",
    "teal": "#147D7E",
    "gold": "#D49A18",
    "blue": "#3B6EA8",
    "gray": "#7A7F87",
    "ink": "#20242A",
}

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

@dataclass(frozen=True)
class ShapleyEfficiencyReport:
    shapley_sum: float
    total_value_delta: float
    efficiency_error: float
    satisfies_efficiency: bool


@dataclass(frozen=True)
class VLMModalitySHAPReport:
    modality_values: t.Tensor
    baseline_score: float
    image_only_score: float
    text_only_score: float
    full_score: float
    synergy: float
    detects_synergy: bool
    satisfies_efficiency: bool


@dataclass(frozen=True)
class VLMRegionSHAPReport:
    region_values: t.Tensor
    region_names: tuple[str, ...]
    target_region: str
    target_value: float
    max_background_value: float
    localizes_target: bool
    satisfies_efficiency: bool

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 1. Exact finite games

For players $N=\{0,\ldots,n-1\}$, a game assigns a value $v(S)$ to every coalition $S\subseteq N$.
Exact Shapley attribution is only meaningful here if the table really contains all $2^n$ coalitions.
This gives us a cheap first checkpoint before any model is loaded.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - enumerate and validate every coalition

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-20 minutes on this exercise.
> ```

> **Difficulty:** medium
> **Importance:** high
> **Suggested time:** 10 minutes

Implement `all_coalitions` and `normalize_coalition_values`. The latter must reject incomplete games
instead of silently turning a missing intervention into a zero.

<details>
<summary>Expected output</summary>

```text
All tests in `test_all_coalitions_and_normalization` passed!
```

</details>

<details>
<summary>Help - common bug</summary>

Iterate subset sizes from `0` through `num_players`; `itertools.combinations` gives each subset
once. Normalize keys to `frozenset` before comparing with the expected set.

</details>

<details>
<summary>Common bugs</summary>

- Starting at subset size one and losing the baseline.
- Stopping before the full coalition.
- Checking only the number of entries, which misses duplicated or invalid keys.

</details>

<details>
<summary>Interpretation</summary>

This is a scientific guardrail, not bookkeeping. Every omitted coalition changes which contexts a
player is averaged over.

</details>

<details>
<summary>Solution</summary>

```python
def region_all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    players = range(num_players)
    coalitions: list[Coalition] = []
    for size in range(num_players + 1):
        coalitions.extend(
            frozenset(group) for group in itertools.combinations(players, size)
        )
    return tuple(coalitions)


def region_normalize_coalition_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> dict[Coalition, float]:
    values = {frozenset(key): float(value) for key, value in coalition_values.items()}
    missing = set(region_all_coalitions(num_players)) - set(values)
    if missing:
        raise ValueError(f"coalition value table is missing {len(missing)} coalitions.")
    return values
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def region_all_coalitions(num_players: int) -> tuple[Coalition, ...]:
#     raise NotImplementedError()


# def region_normalize_coalition_values(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
# ) -> dict[Coalition, float]:
#     raise NotImplementedError()


# if MAIN:
#     region_tests.test_all_coalitions_and_normalization(region_all_coalitions, region_normalize_coalition_values)
# END EXERCISE
# SOLUTION
def region_all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    players = range(num_players)
    coalitions: list[Coalition] = []
    for size in range(num_players + 1):
        coalitions.extend(
            frozenset(group) for group in itertools.combinations(players, size)
        )
    return tuple(coalitions)


def region_normalize_coalition_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> dict[Coalition, float]:
    values = {frozenset(key): float(value) for key, value in coalition_values.items()}
    missing = set(region_all_coalitions(num_players)) - set(values)
    if missing:
        raise ValueError(f"coalition value table is missing {len(missing)} coalitions.")
    return values


# HIDE
if MAIN:
    region_tests.test_all_coalitions_and_normalization(region_all_coalitions, region_normalize_coalition_values)
# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compute exact Shapley values and verify efficiency

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-20 minutes on this exercise.
> ```

> **Difficulty:** hard
> **Importance:** high
> **Suggested time:** 20 minutes

Implement the factorial-weighted marginal-contribution sum. Then verify $\sum_i
\phi_i=v(N)-v(\varnothing)$ on the same complete table.

<details>
<summary>Expected output</summary>

```text
All tests in `test_exact_shapley_values_splits_two_player_synergy` passed!
All tests in `test_shapley_efficiency_report_requires_complete_coalition_table` passed!
```

</details>

<details>
<summary>Help - common bug</summary>

For player $i$ and coalition $S$ not containing it, use weight $|S|!(n-|S|-1)!/n!$ and marginal
value $v(S\cup\{i\})-v(S)$.

</details>

<details>
<summary>Common bugs</summary>

- Averaging leave-one-out effects uniformly.
- Including the player inside `S` before computing the marginal.
- Comparing the attribution sum to `v(N)` instead of `v(N)-v(empty)`.

</details>

<details>
<summary>Interpretation</summary>

Efficiency catches many implementation errors, but it does not prove that your player definition or
intervention is scientifically appropriate. We will test those separately.

</details>

<details>
<summary>Solution</summary>

```python
def region_exact_shapley_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> t.Tensor:
    values = region_normalize_coalition_values(coalition_values, num_players=num_players)
    shapley = t.zeros(num_players, dtype=t.float64)
    denominator = math.factorial(num_players)
    for player in range(num_players):
        others = [candidate for candidate in range(num_players) if candidate != player]
        for size in range(num_players):
            weight = (
                math.factorial(size)
                * math.factorial(num_players - size - 1)
                / denominator
            )
            for group in itertools.combinations(others, size):
                coalition = frozenset(group)
                shapley[player] += weight * (
                    values[coalition | {player}] - values[coalition]
                )
    return shapley


def shapley_efficiency_report(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    tolerance: float = 1e-9,
) -> ShapleyEfficiencyReport:
    values = region_normalize_coalition_values(coalition_values, num_players=num_players)
    shapley = region_exact_shapley_values(values, num_players=num_players)
    total_delta = values[frozenset(range(num_players))] - values[frozenset()]
    shapley_sum = float(shapley.sum().item())
    efficiency_error = abs(shapley_sum - total_delta)
    return ShapleyEfficiencyReport(
        shapley_sum=shapley_sum,
        total_value_delta=total_delta,
        efficiency_error=efficiency_error,
        satisfies_efficiency=efficiency_error <= tolerance,
    )
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def region_exact_shapley_values(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
# ) -> t.Tensor:
#     raise NotImplementedError()


# def shapley_efficiency_report(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
#     tolerance: float = 1e-9,
# ) -> ShapleyEfficiencyReport:
#     raise NotImplementedError()


# if MAIN:
#     region_tests.test_exact_shapley_values_splits_two_player_synergy(region_exact_shapley_values)
#     region_tests.test_shapley_efficiency_report_requires_complete_coalition_table(shapley_efficiency_report)
# END EXERCISE
# SOLUTION
def region_exact_shapley_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> t.Tensor:
    values = region_normalize_coalition_values(coalition_values, num_players=num_players)
    shapley = t.zeros(num_players, dtype=t.float64)
    denominator = math.factorial(num_players)
    for player in range(num_players):
        others = [candidate for candidate in range(num_players) if candidate != player]
        for size in range(num_players):
            weight = (
                math.factorial(size)
                * math.factorial(num_players - size - 1)
                / denominator
            )
            for group in itertools.combinations(others, size):
                coalition = frozenset(group)
                shapley[player] += weight * (
                    values[coalition | {player}] - values[coalition]
                )
    return shapley


def shapley_efficiency_report(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    tolerance: float = 1e-9,
) -> ShapleyEfficiencyReport:
    values = region_normalize_coalition_values(coalition_values, num_players=num_players)
    shapley = region_exact_shapley_values(values, num_players=num_players)
    total_delta = values[frozenset(range(num_players))] - values[frozenset()]
    shapley_sum = float(shapley.sum().item())
    efficiency_error = abs(shapley_sum - total_delta)
    return ShapleyEfficiencyReport(
        shapley_sum=shapley_sum,
        total_value_delta=total_delta,
        efficiency_error=efficiency_error,
        satisfies_efficiency=efficiency_error <= tolerance,
    )


# HIDE
if MAIN:
    region_tests.test_exact_shapley_values_splits_two_player_synergy(region_exact_shapley_values)
    region_tests.test_shapley_efficiency_report_requires_complete_coalition_table(shapley_efficiency_report)
# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 2. Toy modality game: can two weak cues become strong together?

Player `0` is an image replacement and player `1` is a text replacement. On the toy game, image
evidence contributes `1.0`, text evidence contributes `0.5`, and their joint presence contributes
another `2.0`. Because Shapley averages over orderings, each modality receives half of this
interaction.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the image-text coalition table

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-20 minutes on this exercise.
> ```

> **Difficulty:** medium
> **Importance:** high
> **Suggested time:** 10 minutes

Implement a reusable `coalition_values_from_function`, then construct the complete two-player
modality game. Keep the raw four scores visible: they are the evidence from which attribution is
derived.

<details>
<summary>Expected output</summary>

```text
All tests in `test_vlm_modality_game_contains_expected_image_text_coalitions` passed!
```

</details>

<details>
<summary>Help - common bug</summary>

Write one small value function that checks whether player `0` and player `1` are present. Add the
interaction only when both are present.

</details>

<details>
<summary>Common bugs</summary>

- Adding synergy to an individual player.
- Returning only the three non-empty coalitions.
- Confusing player identity with subset position.

</details>

<details>
<summary>Interpretation</summary>

The coalition table separates the observable score function from the attribution rule. This makes it
possible to inspect whether a surprising attribution comes from Shapley or from the intervention
design.

</details>

<details>
<summary>Solution</summary>

```python
def coalition_values_from_function(
    num_players: int,
    value_fn: Callable[[Coalition], float],
) -> dict[Coalition, float]:
    return {
        coalition: float(value_fn(coalition))
        for coalition in region_all_coalitions(num_players)
    }


def vlm_modality_game(
    *,
    image_weight: float = 1.0,
    text_weight: float = 0.5,
    synergy_weight: float = 2.0,
) -> dict[Coalition, float]:
    def value_fn(coalition: Coalition) -> float:
        score = 0.0
        if 0 in coalition:
            score += image_weight
        if 1 in coalition:
            score += text_weight
        if 0 in coalition and 1 in coalition:
            score += synergy_weight
        return score

    return coalition_values_from_function(2, value_fn)
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def coalition_values_from_function(
#     num_players: int,
#     value_fn: Callable[[Coalition], float],
# ) -> dict[Coalition, float]:
#     raise NotImplementedError()


# def vlm_modality_game(
#     *,
#     image_weight: float = 1.0,
#     text_weight: float = 0.5,
#     synergy_weight: float = 2.0,
# ) -> dict[Coalition, float]:
#     raise NotImplementedError()


# if MAIN:
#     region_tests.test_vlm_modality_game_contains_expected_image_text_coalitions(vlm_modality_game)
# END EXERCISE
# SOLUTION
def coalition_values_from_function(
    num_players: int,
    value_fn: Callable[[Coalition], float],
) -> dict[Coalition, float]:
    return {
        coalition: float(value_fn(coalition))
        for coalition in region_all_coalitions(num_players)
    }


def vlm_modality_game(
    *,
    image_weight: float = 1.0,
    text_weight: float = 0.5,
    synergy_weight: float = 2.0,
) -> dict[Coalition, float]:
    def value_fn(coalition: Coalition) -> float:
        score = 0.0
        if 0 in coalition:
            score += image_weight
        if 1 in coalition:
            score += text_weight
        if 0 in coalition and 1 in coalition:
            score += synergy_weight
        return score

    return coalition_values_from_function(2, value_fn)


# HIDE
if MAIN:
    region_tests.test_vlm_modality_game_contains_expected_image_text_coalitions(vlm_modality_game)
# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure synergy without breaking efficiency

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-20 minutes on this exercise.
> ```

> **Difficulty:** medium
> **Importance:** high
> **Suggested time:** 10 minutes

Compute modality Shapley values, the four coalition scores, and the interaction contrast `full -
image_only - text_only + baseline`. A positive result must pass both the synergy threshold and
efficiency.

<details>
<summary>Expected output</summary>

```text
All tests in `test_vlm_modality_shap_report_detects_synergy_and_efficiency` passed!
modality_values = [2.0, 1.5]; synergy = 2.0
```

</details>

<details>
<summary>Help - common bug</summary>

Read each named score from the coalition table rather than reconstructing it from the Shapley
values. The interaction contrast and efficiency answer different questions.

</details>

<details>
<summary>Common bugs</summary>

- Calling `full - image_only` the interaction.
- Declaring multimodal synergy from a full score alone.
- Ignoring a failed efficiency invariant.

</details>

<details>
<summary>Interpretation</summary>

Shapley splits interaction credit; it does not make the interaction disappear. Reporting the
separate synergy contrast prevents a large shared effect from being mistaken for two independent
modality effects.

</details>

<details>
<summary>Solution</summary>

```python
def vlm_modality_shap_report(
    *,
    image_weight: float = 1.0,
    text_weight: float = 0.5,
    synergy_weight: float = 2.0,
    min_synergy: float = 1.0,
    tolerance: float = 1e-9,
) -> VLMModalitySHAPReport:
    values = vlm_modality_game(
        image_weight=image_weight,
        text_weight=text_weight,
        synergy_weight=synergy_weight,
    )
    modality_values = region_exact_shapley_values(values, num_players=2)
    baseline = values[frozenset()]
    image_only = values[frozenset({0})]
    text_only = values[frozenset({1})]
    full = values[frozenset({0, 1})]
    synergy = full - image_only - text_only + baseline
    efficiency_error = abs(float(modality_values.sum().item()) - (full - baseline))
    return VLMModalitySHAPReport(
        modality_values=modality_values,
        baseline_score=baseline,
        image_only_score=image_only,
        text_only_score=text_only,
        full_score=full,
        synergy=synergy,
        detects_synergy=synergy >= min_synergy,
        satisfies_efficiency=efficiency_error <= tolerance,
    )
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def vlm_modality_shap_report(
#     *,
#     image_weight: float = 1.0,
#     text_weight: float = 0.5,
#     synergy_weight: float = 2.0,
#     min_synergy: float = 1.0,
#     tolerance: float = 1e-9,
# ) -> VLMModalitySHAPReport:
#     raise NotImplementedError()


# if MAIN:
#     region_tests.test_vlm_modality_shap_report_detects_synergy_and_efficiency(vlm_modality_shap_report)
# END EXERCISE
# SOLUTION
def vlm_modality_shap_report(
    *,
    image_weight: float = 1.0,
    text_weight: float = 0.5,
    synergy_weight: float = 2.0,
    min_synergy: float = 1.0,
    tolerance: float = 1e-9,
) -> VLMModalitySHAPReport:
    values = vlm_modality_game(
        image_weight=image_weight,
        text_weight=text_weight,
        synergy_weight=synergy_weight,
    )
    modality_values = region_exact_shapley_values(values, num_players=2)
    baseline = values[frozenset()]
    image_only = values[frozenset({0})]
    text_only = values[frozenset({1})]
    full = values[frozenset({0, 1})]
    synergy = full - image_only - text_only + baseline
    efficiency_error = abs(float(modality_values.sum().item()) - (full - baseline))
    return VLMModalitySHAPReport(
        modality_values=modality_values,
        baseline_score=baseline,
        image_only_score=image_only,
        text_only_score=text_only,
        full_score=full,
        synergy=synergy,
        detects_synergy=synergy >= min_synergy,
        satisfies_efficiency=efficiency_error <= tolerance,
    )


# HIDE
if MAIN:
    region_tests.test_vlm_modality_shap_report_detects_synergy_and_efficiency(vlm_modality_shap_report)
# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 3. Region game: make the interventions inspectable

We now use three players with fixed semantic roles:

| player | intervention | role |
|---:|---|---|
| 0 | red square | target object evidence |
| 1 | gray background | negative control |
| 2 | text `RED` | OCR-like shortcut |

The background is deliberately uninformative in the toy oracle. The OCR cue is useful but not the
target region. This lets us distinguish object localization from shortcut use before asking CLIP.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - render all eight region interventions

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-20 minutes on this exercise.
> ```

> **Difficulty:** medium
> **Importance:** high
> **Suggested time:** 10 minutes

Implement the deterministic 224x224 renderer. The test inspects exact pixels and requires all eight
object/background/OCR coalitions to be visually distinct.

<details>
<summary>Expected output</summary>

```text
All tests in `test_render_region_clip_image_has_exact_components` passed!
```

</details>

<details>
<summary>Help - common bug</summary>

Create the background first, then add the red rectangle and OCR text conditionally. Use fixed
coordinates so the interventions are reproducible.

</details>

<details>
<summary>Common bugs</summary>

- Drawing the background after the object and erasing it.
- Reusing one mutable image for several coalitions.
- Rendering an OCR flag that does not change any pixels.

</details>

<details>
<summary>Interpretation</summary>

A region player is not an abstract label: it is a specific image-generating intervention. Seeing
every coalition is necessary for judging whether the attribution game is well posed.

</details>

<details>
<summary>Solution</summary>

```python
def render_region_clip_image(
    *,
    object_present: bool,
    background_present: bool,
    ocr_present: bool,
):
    from PIL import Image, ImageDraw

    background = (230, 230, 230) if background_present else "white"
    image = Image.new("RGB", (224, 224), background)
    draw = ImageDraw.Draw(image)
    if object_present:
        draw.rectangle([55, 45, 169, 159], fill="red")
    if ocr_present:
        draw.text((88, 178), "RED", fill="black")
    return image
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def render_region_clip_image(
#     *,
#     object_present: bool,
#     background_present: bool,
#     ocr_present: bool,
# ):
#     raise NotImplementedError()


# if MAIN:
#     region_tests.test_render_region_clip_image_has_exact_components(render_region_clip_image)
# END EXERCISE
# SOLUTION
def render_region_clip_image(
    *,
    object_present: bool,
    background_present: bool,
    ocr_present: bool,
):
    from PIL import Image, ImageDraw

    background = (230, 230, 230) if background_present else "white"
    image = Image.new("RGB", (224, 224), background)
    draw = ImageDraw.Draw(image)
    if object_present:
        draw.rectangle([55, 45, 169, 159], fill="red")
    if ocr_present:
        draw.text((88, 178), "RED", fill="black")
    return image


# HIDE
if MAIN:
    region_tests.test_render_region_clip_image_has_exact_components(render_region_clip_image)
# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - encode the object/OCR ground-truth game

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-20 minutes on this exercise.
> ```

> **Difficulty:** medium
> **Importance:** high
> **Suggested time:** 10 minutes

Build the complete three-player toy game. The object contributes `2.0`, OCR contributes `0.75`,
their interaction contributes `0.5`, and the background contributes exactly zero.

<details>
<summary>Expected output</summary>

```text
All tests in `test_vlm_region_game_keeps_background_as_negative_control` passed!
```

</details>

<details>
<summary>Help - common bug</summary>

Player `1` never changes the toy value. Keep it in the coalition table anyway: a dummy player should
receive exactly zero Shapley attribution.

</details>

<details>
<summary>Common bugs</summary>

- Dropping the control player and reducing the game to two players.
- Adding the interaction when only one of object/OCR is present.
- Treating background absence as missing data rather than an intervention.

</details>

<details>
<summary>Interpretation</summary>

The zero-valued background tests the Shapley dummy axiom and gives a ground-truth negative control
for the later learned model.

</details>

<details>
<summary>Solution</summary>

```python
def vlm_region_game(
    *,
    object_weight: float = 2.0,
    ocr_weight: float = 0.75,
    object_ocr_interaction: float = 0.5,
) -> dict[Coalition, float]:
    def value_fn(coalition: Coalition) -> float:
        score = 0.0
        if 0 in coalition:
            score += object_weight
        if 2 in coalition:
            score += ocr_weight
        if 0 in coalition and 2 in coalition:
            score += object_ocr_interaction
        return score

    return coalition_values_from_function(3, value_fn)
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def vlm_region_game(
#     *,
#     object_weight: float = 2.0,
#     ocr_weight: float = 0.75,
#     object_ocr_interaction: float = 0.5,
# ) -> dict[Coalition, float]:
#     raise NotImplementedError()


# if MAIN:
#     region_tests.test_vlm_region_game_keeps_background_as_negative_control(vlm_region_game)
# END EXERCISE
# SOLUTION
def vlm_region_game(
    *,
    object_weight: float = 2.0,
    ocr_weight: float = 0.75,
    object_ocr_interaction: float = 0.5,
) -> dict[Coalition, float]:
    def value_fn(coalition: Coalition) -> float:
        score = 0.0
        if 0 in coalition:
            score += object_weight
        if 2 in coalition:
            score += ocr_weight
        if 0 in coalition and 2 in coalition:
            score += object_ocr_interaction
        return score

    return coalition_values_from_function(3, value_fn)


# HIDE
if MAIN:
    region_tests.test_vlm_region_game_keeps_background_as_negative_control(vlm_region_game)
# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - localize the target region with a margin

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-20 minutes on this exercise.
> ```

> **Difficulty:** medium
> **Importance:** high
> **Suggested time:** 10 minutes

Compute exact region Shapley values and require the object attribution to exceed the largest
absolute non-object attribution by `min_margin`. Also retain the region names and efficiency result.

<details>
<summary>Expected output</summary>

```text
All tests in `test_vlm_region_shap_report_localizes_object_region` passed!
region_values = [2.25, 0.0, 1.0]; localizes_target = True
```

</details>

<details>
<summary>Help - common bug</summary>

Find the target index from `region_names`; compare its signed value with the maximum absolute
control value. This makes a large negative control attribution visible rather than harmless-looking.

</details>

<details>
<summary>Common bugs</summary>

- Comparing only with background while ignoring OCR.
- Taking the absolute value of the target attribution.
- Losing the semantic order between labels and values.

</details>

<details>
<summary>Interpretation</summary>

The margin is a falsifiable localization criterion. The object can still win while OCR matters; the
question is whether it wins by enough to support the stated claim.

</details>

<details>
<summary>Solution</summary>

```python
def vlm_region_shap_report(
    *,
    region_names: tuple[str, ...] = ("object", "background", "ocr_text"),
    target_region: str = "object",
    min_margin: float = 0.5,
    tolerance: float = 1e-9,
) -> VLMRegionSHAPReport:
    if len(region_names) != 3:
        raise ValueError("region_names must name object, background, and OCR regions.")
    if target_region not in region_names:
        raise ValueError("target_region must be one of region_names.")

    values = vlm_region_game()
    region_values = region_exact_shapley_values(values, num_players=3)
    target_index = region_names.index(target_region)
    target_value = float(region_values[target_index].item())
    max_background = max(
        abs(float(value.item()))
        for index, value in enumerate(region_values)
        if index != target_index
    )
    efficiency = shapley_efficiency_report(values, num_players=3, tolerance=tolerance)
    return VLMRegionSHAPReport(
        region_values=region_values,
        region_names=region_names,
        target_region=target_region,
        target_value=target_value,
        max_background_value=max_background,
        localizes_target=target_value >= max_background + min_margin,
        satisfies_efficiency=efficiency.satisfies_efficiency,
    )
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# EXERCISE
# def vlm_region_shap_report(
#     *,
#     region_names: tuple[str, ...] = ("object", "background", "ocr_text"),
#     target_region: str = "object",
#     min_margin: float = 0.5,
#     tolerance: float = 1e-9,
# ) -> VLMRegionSHAPReport:
#     raise NotImplementedError()


# if MAIN:
#     region_tests.test_vlm_region_shap_report_localizes_object_region(vlm_region_shap_report)
# END EXERCISE
# SOLUTION
def vlm_region_shap_report(
    *,
    region_names: tuple[str, ...] = ("object", "background", "ocr_text"),
    target_region: str = "object",
    min_margin: float = 0.5,
    tolerance: float = 1e-9,
) -> VLMRegionSHAPReport:
    if len(region_names) != 3:
        raise ValueError("region_names must name object, background, and OCR regions.")
    if target_region not in region_names:
        raise ValueError("target_region must be one of region_names.")

    values = vlm_region_game()
    region_values = region_exact_shapley_values(values, num_players=3)
    target_index = region_names.index(target_region)
    target_value = float(region_values[target_index].item())
    max_background = max(
        abs(float(value.item()))
        for index, value in enumerate(region_values)
        if index != target_index
    )
    efficiency = shapley_efficiency_report(values, num_players=3, tolerance=tolerance)
    return VLMRegionSHAPReport(
        region_values=region_values,
        region_names=region_names,
        target_region=target_region,
        target_value=target_value,
        max_background_value=max_background,
        localizes_target=target_value >= max_background + min_margin,
        satisfies_efficiency=efficiency.satisfies_efficiency,
    )


# HIDE
if MAIN:
    region_tests.test_vlm_region_shap_report_localizes_object_region(vlm_region_shap_report)
# END HIDE

# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Toy Ground Truth - inspect the oracle before the model
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

if MAIN:
    toy_modality = vlm_modality_shap_report()
if MAIN:
    toy_region = vlm_region_shap_report()
if MAIN:
    toy_modality_game_values = vlm_modality_game()
if MAIN:
    toy_region_game_values = vlm_region_game()
if MAIN:

    region_fig, region_axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
modality_labels = ["empty", "image", "text", "image+text"]
if MAIN:
    modality_scores = [
        toy_modality_game_values[frozenset()],
        toy_modality_game_values[frozenset({0})],
        toy_modality_game_values[frozenset({1})],
        toy_modality_game_values[frozenset({0, 1})],
    ]
if MAIN:
    region_axes[0, 0].bar(modality_labels, modality_scores, color=[COLORS["gray"], COLORS["teal"], COLORS["gold"], COLORS["blue"]])
if MAIN:
    region_axes[0, 0].set_title("Toy modality coalition values")
if MAIN:
    region_axes[0, 0].set_ylabel("v(S)")
if MAIN:
    region_axes[0, 1].bar(["image", "text"], toy_modality.modality_values.tolist(), color=[COLORS["teal"], COLORS["gold"]])
if MAIN:
    region_axes[0, 1].set_title(f"Exact modality Shapley (synergy={toy_modality.synergy:.1f})")

region_labels = ["empty", "object", "background", "OCR", "object+OCR", "full"]
if MAIN:
    region_keys = [frozenset(), frozenset({0}), frozenset({1}), frozenset({2}), frozenset({0, 2}), frozenset({0, 1, 2})]
if MAIN:
    region_axes[1, 0].bar(region_labels, [toy_region_game_values[key] for key in region_keys], color=[COLORS["gray"], COLORS["red"], COLORS["gray"], COLORS["gold"], COLORS["blue"], COLORS["teal"]])
if MAIN:
    region_axes[1, 0].tick_params(axis="x", rotation=25)
if MAIN:
    region_axes[1, 0].set_title("Toy region coalition values")
if MAIN:
    region_axes[1, 0].set_ylabel("v(S)")
if MAIN:
    region_axes[1, 1].bar(toy_region.region_names, toy_region.region_values.tolist(), color=[COLORS["red"], COLORS["gray"], COLORS["gold"]])
if MAIN:
    region_axes[1, 1].axhline(0, color=COLORS["ink"], linewidth=0.8)
if MAIN:
    region_axes[1, 1].set_title("Exact region Shapley (known answer)")
if MAIN:
    region_fig.suptitle("Ground truth first: interaction is shared; the dummy background stays at zero", fontsize=14)
if MAIN:
    toy_asset = assets_dir / "vlm_modality_region_toy_ground_truth.png"
if MAIN:
    region_fig.savefig(toy_asset, dpi=170, bbox_inches="tight")
if MAIN:
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected figure (make your prediction first)</summary>

<img src="../../exercises/part7_token_region_shap/media/vlm_modality_region_toy_ground_truth.png" alt="Toy modality and region ground truth" width="950">

</details>

<details>
<summary>Interpretation</summary>

The modality interaction of `2.0` is split equally, producing image/text values `[2.0, 1.5]`. In the
region game, the object/OCR interaction of `0.5` is also split, producing `[2.25, 0.0, 1.0]`. The
background receives exactly zero even though it appears in half the coalitions. This is the behavior
we expect before accepting any learned-model result.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 4. Signature Result - score every rendered coalition with pinned CLIP

We now run `openai/clip-vit-base-patch32` at pinned revision
`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` on CUDA. There is **no CPU or synthetic-score fallback**.

The modality game uses counterfactual replacements, not literal absence:

- image player absent/present means **blue circle / red square**;
- text player absent/present means **neutral “a photo” / target “a red square”**.

The region game renders all eight combinations of object, gray background, and OCR text, always
scored against “a red square”. The target-vs-distractor control separately checks that the full
red-square image scores above “a blue circle”.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

region_reference_MAIN = False
if region_reference_MAIN:
    # %%
    """Reference solutions for [16.5] VLM Modality and Region SHAP."""

import itertools
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch as t

region_reference_chapter = "chapter16_shapley_attribution_baselines"
if region_reference_MAIN:
    region_reference_root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / region_reference_chapter).exists())
if region_reference_MAIN:
    if str(region_reference_root_dir) not in sys.path:
        sys.path.append(str(region_reference_root_dir))

region_reference_MAIN = False
Coalition = frozenset[int]

region_reference_REAL_CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
region_reference_REAL_CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
region_reference_REAL_CLIP_NEUTRAL_TEXT = "a photo"
region_reference_REAL_CLIP_TARGET_TEXT = "a red square"
region_reference_REAL_CLIP_DISTRACTOR_TEXT = "a blue circle"
region_reference_REAL_CLIP_MODALITY_SYNERGY_MIN = 2.0
region_reference_REAL_CLIP_REGION_MARGIN_MIN = 1.0
region_reference_REAL_CLIP_TARGET_DISTRACTOR_MARGIN_MIN = 2.0


@dataclass(frozen=True)
class region_reference_ShapleyEfficiencyReport:
    shapley_sum: float
    total_value_delta: float
    efficiency_error: float
    satisfies_efficiency: bool


@dataclass(frozen=True)
class region_reference_VLMModalitySHAPReport:
    modality_values: t.Tensor
    baseline_score: float
    image_only_score: float
    text_only_score: float
    full_score: float
    synergy: float
    detects_synergy: bool
    satisfies_efficiency: bool


@dataclass(frozen=True)
class region_reference_VLMRegionSHAPReport:
    region_values: t.Tensor
    region_names: tuple[str, ...]
    target_region: str
    target_value: float
    max_background_value: float
    localizes_target: bool
    satisfies_efficiency: bool


# %%
def region_reference_all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    """Return every player subset for a finite cooperative game."""

    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    players = range(num_players)
    coalitions: list[Coalition] = []
    for size in range(num_players + 1):
        coalitions.extend(frozenset(group) for group in itertools.combinations(players, size))
    return tuple(coalitions)


def region_reference_normalize_coalition_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> dict[Coalition, float]:
    """Normalize coalition keys and require a complete value table."""

    values = {frozenset(key): float(value) for key, value in coalition_values.items()}
    expected = set(region_reference_all_coalitions(num_players))
    missing = expected - set(values)
    if missing:
        raise ValueError(f"coalition value table is missing {len(missing)} coalitions.")
    return values


def region_reference_coalition_values_from_function(
    num_players: int,
    value_fn: Callable[[Coalition], float],
) -> dict[Coalition, float]:
    """Evaluate `value_fn` on the complete coalition table."""

    return {coalition: float(value_fn(coalition)) for coalition in region_reference_all_coalitions(num_players)}


def region_reference_exact_shapley_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> t.Tensor:
    """Compute exact Shapley values by summing weighted marginal effects."""

    values = region_reference_normalize_coalition_values(coalition_values, num_players=num_players)
    shapley = t.zeros(num_players, dtype=t.float64)
    denominator = math.factorial(num_players)
    for player in range(num_players):
        others = [candidate for candidate in range(num_players) if candidate != player]
        for size in range(num_players):
            weight = (
                math.factorial(size)
                * math.factorial(num_players - size - 1)
                / denominator
            )
            for group in itertools.combinations(others, size):
                coalition = frozenset(group)
                shapley[player] += weight * (values[coalition | {player}] - values[coalition])
    return shapley


def region_reference_shapley_efficiency_report(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    tolerance: float = 1e-9,
) -> region_reference_ShapleyEfficiencyReport:
    """Check that Shapley values sum to `full_coalition - empty_coalition`."""

    values = region_reference_normalize_coalition_values(coalition_values, num_players=num_players)
    shapley = region_reference_exact_shapley_values(values, num_players=num_players)
    total_delta = values[frozenset(range(num_players))] - values[frozenset()]
    shapley_sum = float(shapley.sum().item())
    efficiency_error = abs(shapley_sum - total_delta)
    return region_reference_ShapleyEfficiencyReport(
        shapley_sum=shapley_sum,
        total_value_delta=total_delta,
        efficiency_error=efficiency_error,
        satisfies_efficiency=efficiency_error <= tolerance,
    )


def region_reference_vlm_modality_game(
    *,
    image_weight: float = 1.0,
    text_weight: float = 0.5,
    synergy_weight: float = 2.0,
) -> dict[Coalition, float]:
    """Return a two-player image/text game with multimodal synergy."""

    def value_fn(coalition: Coalition) -> float:
        image_present = 0 in coalition
        text_present = 1 in coalition
        score = 0.0
        if image_present:
            score += image_weight
        if text_present:
            score += text_weight
        if image_present and text_present:
            score += synergy_weight
        return score

    return region_reference_coalition_values_from_function(2, value_fn)


def region_reference_vlm_modality_shap_report(
    *,
    image_weight: float = 1.0,
    text_weight: float = 0.5,
    synergy_weight: float = 2.0,
    min_synergy: float = 1.0,
    tolerance: float = 1e-9,
) -> region_reference_VLMModalitySHAPReport:
    """Compute modality Shapley values and detect image/text synergy."""

    values = region_reference_vlm_modality_game(
        image_weight=image_weight,
        text_weight=text_weight,
        synergy_weight=synergy_weight,
    )
    modality_values = region_reference_exact_shapley_values(values, num_players=2)
    baseline = values[frozenset()]
    image_only = values[frozenset({0})]
    text_only = values[frozenset({1})]
    full = values[frozenset({0, 1})]
    synergy = full - image_only - text_only + baseline
    efficiency_error = abs(float(modality_values.sum().item()) - (full - baseline))
    return region_reference_VLMModalitySHAPReport(
        modality_values=modality_values,
        baseline_score=baseline,
        image_only_score=image_only,
        text_only_score=text_only,
        full_score=full,
        synergy=synergy,
        detects_synergy=synergy >= min_synergy,
        satisfies_efficiency=efficiency_error <= tolerance,
    )


def region_reference_vlm_region_game(
    *,
    object_weight: float = 2.0,
    ocr_weight: float = 0.75,
    object_ocr_interaction: float = 0.5,
) -> dict[Coalition, float]:
    """Return a three-player object/background/OCR region game."""

    def value_fn(coalition: Coalition) -> float:
        object_present = 0 in coalition
        ocr_present = 2 in coalition
        score = 0.0
        if object_present:
            score += object_weight
        if ocr_present:
            score += ocr_weight
        if object_present and ocr_present:
            score += object_ocr_interaction
        return score

    return region_reference_coalition_values_from_function(3, value_fn)


def region_reference_vlm_region_shap_report(
    *,
    region_names: tuple[str, ...] = ("object", "background", "ocr_text"),
    target_region: str = "object",
    min_margin: float = 0.5,
    tolerance: float = 1e-9,
) -> region_reference_VLMRegionSHAPReport:
    """Compute structured region Shapley values and check target localization."""

    if len(region_names) != 3:
        raise ValueError("region_names must name object, background, and OCR regions.")
    if target_region not in region_names:
        raise ValueError("target_region must be one of region_names.")

    values = region_reference_vlm_region_game()
    region_values = region_reference_exact_shapley_values(values, num_players=3)
    target_index = region_names.index(target_region)
    target_value = float(region_values[target_index].item())
    max_background = max(
        abs(float(value.item()))
        for index, value in enumerate(region_values)
        if index != target_index
    )
    efficiency = region_reference_shapley_efficiency_report(values, num_players=3, tolerance=tolerance)
    return region_reference_VLMRegionSHAPReport(
        region_values=region_values,
        region_names=region_names,
        target_region=target_region,
        target_value=target_value,
        max_background_value=max_background,
        localizes_target=target_value >= max_background + min_margin,
        satisfies_efficiency=efficiency.satisfies_efficiency,
    )


def region_reference_render_shape_image(color: str, shape: str):
    """Render a deterministic 224x224 colored-shape image for CLIP preflights."""

    from PIL import Image, ImageDraw

    image = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(image)
    bbox = [55, 55, 169, 169]
    if shape == "square":
        draw.rectangle(bbox, fill=color)
    elif shape == "circle":
        draw.ellipse(bbox, fill=color)
    else:
        raise ValueError("shape must be 'square' or 'circle'.")
    return image


def region_reference_render_region_clip_image(
    *,
    object_present: bool,
    background_present: bool,
    ocr_present: bool,
):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (224, 224), (230, 230, 230) if background_present else "white")
    draw = ImageDraw.Draw(image)
    if object_present:
        draw.rectangle([55, 45, 169, 159], fill="red")
    if ocr_present:
        draw.text((88, 178), "RED", fill="black")
    return image


def region_reference__clip_scores(model, processor, *, images, texts, device: t.device) -> list[float]:
    inputs = processor(
        text=list(texts),
        images=list(images),
        return_tensors="pt",
        padding=True,
    ).to(device)
    with t.inference_mode():
        output = model(**inputs)
    logits = output.logits_per_image.detach().float()
    return [float(logits[index, index].item()) for index in range(len(images))]


def region_reference_run_real_clip_vlm_shap_preflight(
    max_vram_gb: float = 24.0,
    *,
    include_visuals: bool = False,
) -> dict:
    from huggingface_hub import snapshot_download
    from transformers import CLIPModel, CLIPProcessor

    device = t.device("cuda")
    t.cuda.reset_peak_memory_stats()
    local_snapshot = snapshot_download(
        region_reference_REAL_CLIP_MODEL_ID,
        revision=region_reference_REAL_CLIP_REVISION,
        allow_patterns=[
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "pytorch_model.bin",
        ],
    )
    processor = CLIPProcessor.from_pretrained(local_snapshot, backend="pil")
    model = CLIPModel.from_pretrained(local_snapshot, use_safetensors=False).to(device)
    model.eval()

    target_image = region_reference_render_shape_image("red", "square")
    distractor_image = region_reference_render_shape_image("blue", "circle")
    modality_coalitions = [frozenset(), frozenset({0}), frozenset({1}), frozenset({0, 1})]
    modality_images = [
        target_image if 0 in coalition else distractor_image
        for coalition in modality_coalitions
    ]
    modality_texts = [
        region_reference_REAL_CLIP_TARGET_TEXT if 1 in coalition else region_reference_REAL_CLIP_NEUTRAL_TEXT
        for coalition in modality_coalitions
    ]
    modality_raw_scores = region_reference__clip_scores(
        model,
        processor,
        images=modality_images,
        texts=modality_texts,
        device=device,
    )
    modality_table = {
        coalition: score for coalition, score in zip(modality_coalitions, modality_raw_scores)
    }
    modality_values = region_reference_exact_shapley_values(modality_table, num_players=2)
    modality_synergy = (
        modality_table[frozenset({0, 1})]
        - modality_table[frozenset({0})]
        - modality_table[frozenset({1})]
        + modality_table[frozenset()]
    )
    modality_efficiency = region_reference_shapley_efficiency_report(modality_table, num_players=2)

    region_coalitions = [
        frozenset(group)
        for size in range(4)
        for group in itertools.combinations(range(3), size)
    ]
    region_images = [
        region_reference_render_region_clip_image(
            object_present=0 in coalition,
            background_present=1 in coalition,
            ocr_present=2 in coalition,
        )
        for coalition in region_coalitions
    ]
    region_scores = region_reference__clip_scores(
        model,
        processor,
        images=region_images,
        texts=[region_reference_REAL_CLIP_TARGET_TEXT] * len(region_images),
        device=device,
    )
    region_table = {
        coalition: score for coalition, score in zip(region_coalitions, region_scores)
    }
    region_values = region_reference_exact_shapley_values(region_table, num_players=3)
    object_value = float(region_values[0].item())
    max_non_object = max(abs(float(value.item())) for value in region_values[1:])
    object_margin = object_value - max_non_object
    region_efficiency = region_reference_shapley_efficiency_report(region_table, num_players=3)

    target_and_distractor_scores = region_reference__clip_scores(
        model,
        processor,
        images=[target_image, target_image],
        texts=[region_reference_REAL_CLIP_TARGET_TEXT, region_reference_REAL_CLIP_DISTRACTOR_TEXT],
        device=device,
    )
    target_distractor_margin = target_and_distractor_scores[0] - target_and_distractor_scores[1]

    t.cuda.synchronize()
    peak_vram_gb = t.cuda.max_memory_allocated() / 1024**3
    preflight_passed = (
        modality_synergy >= region_reference_REAL_CLIP_MODALITY_SYNERGY_MIN
        and modality_efficiency.satisfies_efficiency
        and object_margin >= region_reference_REAL_CLIP_REGION_MARGIN_MIN
        and region_efficiency.satisfies_efficiency
        and target_distractor_margin >= region_reference_REAL_CLIP_TARGET_DISTRACTOR_MARGIN_MIN
        and peak_vram_gb <= max_vram_gb
    )

    visual_payload = None
    if include_visuals:
        visual_payload = {
            "target_image": target_image,
            "distractor_image": distractor_image,
            "target_text": region_reference_REAL_CLIP_TARGET_TEXT,
            "distractor_text": region_reference_REAL_CLIP_DISTRACTOR_TEXT,
            "neutral_text": region_reference_REAL_CLIP_NEUTRAL_TEXT,
            "modality_coalitions": modality_coalitions,
            "modality_images": modality_images,
            "modality_texts": modality_texts,
            "modality_scores": modality_raw_scores,
            "region_coalitions": region_coalitions,
            "region_images": region_images,
            "region_scores": region_scores,
            "target_and_distractor_scores": target_and_distractor_scores,
        }

    del model, processor
    t.cuda.empty_cache()

    result = {
        "preflight_passed": preflight_passed,
        "cuda_available": True,
        "device": t.cuda.get_device_name(0),
        "model_id": region_reference_REAL_CLIP_MODEL_ID,
        "revision": region_reference_REAL_CLIP_REVISION,
        "local_snapshot": str(local_snapshot),
        "claim_scope": "pinned_real_clip_rendered_vlm_shap_preflight",
        "modality_players": ["image", "text"],
        "modality_values": modality_values.tolist(),
        "modality_synergy": modality_synergy,
        "modality_satisfies_efficiency": modality_efficiency.satisfies_efficiency,
        "modality_scores": {str(sorted(coalition)): score for coalition, score in modality_table.items()},
        "region_names": ["object", "background", "ocr_text"],
        "region_values": region_values.tolist(),
        "object_value": object_value,
        "max_non_object_value": max_non_object,
        "object_margin": object_margin,
        "region_satisfies_efficiency": region_efficiency.satisfies_efficiency,
        "target_distractor_margin": target_distractor_margin,
        "peak_vram_gb": peak_vram_gb,
        "within_vram_budget": peak_vram_gb <= max_vram_gb,
        "full_path": "Run modality and region SHAP on a pinned CLIP checkpoint with deterministic rendered image/text coalitions.",
    }
    if visual_payload is not None:
        result["visual_payload"] = visual_payload
    return result


def region_reference_run_real_clip_vlm_shap_signature_result(max_vram_gb: float = 24.0) -> dict:
    """Run the pinned CLIP experiment and retain every learner-facing coalition."""

    return region_reference_run_real_clip_vlm_shap_preflight(
        max_vram_gb=max_vram_gb,
        include_visuals=True,
    )

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

region_reference = SimpleNamespace(
    ShapleyEfficiencyReport=region_reference_ShapleyEfficiencyReport,
    VLMModalitySHAPReport=region_reference_VLMModalitySHAPReport,
    VLMRegionSHAPReport=region_reference_VLMRegionSHAPReport,
    all_coalitions=region_reference_all_coalitions,
    normalize_coalition_values=region_reference_normalize_coalition_values,
    coalition_values_from_function=region_reference_coalition_values_from_function,
    exact_shapley_values=region_reference_exact_shapley_values,
    shapley_efficiency_report=region_reference_shapley_efficiency_report,
    vlm_modality_game=region_reference_vlm_modality_game,
    vlm_modality_shap_report=region_reference_vlm_modality_shap_report,
    vlm_region_game=region_reference_vlm_region_game,
    vlm_region_shap_report=region_reference_vlm_region_shap_report,
    render_shape_image=region_reference_render_shape_image,
    render_region_clip_image=region_reference_render_region_clip_image,
    _clip_scores=region_reference__clip_scores,
    run_real_clip_vlm_shap_preflight=region_reference_run_real_clip_vlm_shap_preflight,
    run_real_clip_vlm_shap_signature_result=region_reference_run_real_clip_vlm_shap_signature_result,
)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

if MAIN:
    signature_result = region_reference.run_real_clip_vlm_shap_signature_result(max_vram_gb=24.0)
if MAIN:
    region_tests.validate_real_clip_vlm_shap_visual_payload(signature_result)
if MAIN:
    payload = signature_result["visual_payload"]
if MAIN:

    print(f"device: {signature_result['device']}")
if MAIN:
    print(f"model: {signature_result['model_id']} @ {signature_result['revision'][:10]}...")
if MAIN:
    print(f"peak VRAM: {signature_result['peak_vram_gb']:.3f} GB")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

def coalition_label(coalition: Coalition, names: tuple[str, ...]) -> str:
    return "+".join(names[index] for index in sorted(coalition)) or "empty"
if MAIN:


    region_rows = [
        {
            "coalition": coalition_label(coalition, ("object", "background", "OCR")),
            "object": 0 in coalition,
            "background": 1 in coalition,
            "OCR": 2 in coalition,
            "CLIP target score": score,
        }
        for coalition, score in zip(
            payload["region_coalitions"], payload["region_scores"]
        )
    ]
if MAIN:
    display(pd.DataFrame(region_rows).round(3))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

if MAIN:
    region_fig, region_axes = plt.subplots(2, 4, figsize=(13.5, 7), constrained_layout=True)
if MAIN:
    for ax, coalition, image, score in zip(
        region_axes.flat,
        payload["region_coalitions"],
        payload["region_images"],
        payload["region_scores"],
    ):
        ax.imshow(image)
        ax.set_title(
            f"{coalition_label(coalition, ('object', 'background', 'OCR'))}\nscore = {score:.2f}",
            fontsize=10,
        )
        ax.axis("off")
if MAIN:
    region_fig.suptitle("Every intervention in the real CLIP region game", fontsize=15)
if MAIN:
    coalition_asset = assets_dir / "vlm_region_clip_coalitions.png"
if MAIN:
    region_fig.savefig(coalition_asset, dpi=180, bbox_inches="tight")
if MAIN:
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected figure (make your prediction first)</summary>

<img src="../../exercises/part7_token_region_shap/media/vlm_region_clip_coalitions.png" alt="All eight rendered CLIP coalitions" width="950">

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

if MAIN:
    modality_labels = [
        coalition_label(coalition, ("image", "text"))
        for coalition in payload["modality_coalitions"]
    ]
if MAIN:
    target_score, distractor_score = payload["target_and_distractor_scores"]
if MAIN:

    region_fig, region_axes = plt.subplots(2, 2, figsize=(11.5, 8), constrained_layout=True)
if MAIN:
    region_axes[0, 0].bar(modality_labels, payload["modality_scores"], color=[COLORS["gray"], COLORS["teal"], COLORS["gold"], COLORS["blue"]])
if MAIN:
    region_axes[0, 0].set_title("Counterfactual modality coalition scores")
if MAIN:
    region_axes[0, 0].set_ylabel("CLIP logit")
if MAIN:
    region_axes[0, 0].tick_params(axis="x", rotation=18)
if MAIN:

    region_axes[0, 1].bar(["image", "text"], signature_result["modality_values"], color=[COLORS["teal"], COLORS["gold"]])
if MAIN:
    region_axes[0, 1].set_title(f"Modality Shapley; interaction = {signature_result['modality_synergy']:.2f}")
if MAIN:
    region_axes[0, 1].set_ylabel("Shapley value")
if MAIN:

    region_axes[1, 0].bar(signature_result["region_names"], signature_result["region_values"], color=[COLORS["red"], COLORS["gray"], COLORS["gold"]])
if MAIN:
    region_axes[1, 0].axhline(0, color=COLORS["ink"], linewidth=0.8)
if MAIN:
    region_axes[1, 0].set_title(f"Region Shapley; object margin = {signature_result['object_margin']:.2f}")
if MAIN:
    region_axes[1, 0].set_ylabel("Shapley value")
if MAIN:

    region_axes[1, 1].bar(["target: red square", "distractor: blue circle"], [target_score, distractor_score], color=[COLORS["red"], COLORS["blue"]])
if MAIN:
    region_axes[1, 1].set_title(f"Caption control; target margin = {signature_result['target_distractor_margin']:.2f}")
if MAIN:
    region_axes[1, 1].set_ylabel("CLIP logit")
if MAIN:
    region_axes[1, 1].tick_params(axis="x", rotation=12)
if MAIN:

    region_fig.suptitle("Pinned CLIP: attribution only passes with its controls", fontsize=15)
if MAIN:
    signature_asset = assets_dir / "vlm_modality_region_live_signature.png"
if MAIN:
    region_fig.savefig(signature_asset, dpi=180, bbox_inches="tight")
if MAIN:
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected figure (make your prediction first)</summary>

<img src="../../exercises/part7_token_region_shap/media/vlm_modality_region_live_signature.png" alt="Pinned CLIP modality and region SHAP signature result" width="950">

</details>

<details>
<summary>What the result says</summary>

On the pinned run, the modality coalition scores are approximately `22.65`, `23.03`, `23.32`, and
`29.56`. Their interaction contrast is about `5.86`, while exact Shapley assigns about `3.31` to the
image replacement and `3.60` to the text replacement. In the region game, object/background/OCR
values are approximately `5.61`, `-0.41`, and `4.23`; the object wins by about `1.38`. The full
red-square image also scores its target caption above the blue-circle distractor by about `3.38`.

The result therefore supports the narrow claim: **for this finite rendered game and pinned score,
the target object has the largest region attribution, the background control does not explain the
result, and image/text evidence interacts positively.**

</details>

<details>
<summary>Why the negative background value is not a bug</summary>

Replacing white with gray slightly lowers the target score on average, so its Shapley value is
negative. We compare the object against the **absolute** non-object attribution when applying the
localization margin; a strong suppressive confound should not be ignored merely because its sign is
negative.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [keep-main]

# Change these values, rerun the cell, and predict which control fails first.
PLAY_IMAGE_WEIGHT = 1.0
PLAY_TEXT_WEIGHT = 0.5
PLAY_SYNERGY = 2.0
PLAY_OBJECT_WEIGHT = 2.0
PLAY_OCR_WEIGHT = 0.75
PLAY_OBJECT_OCR_INTERACTION = 0.5
PLAY_COALITION_INDEX = 7  # 0..7, indexes the real rendered coalitions above
if MAIN:

    play_modality_values = vlm_modality_game(
        image_weight=PLAY_IMAGE_WEIGHT,
        text_weight=PLAY_TEXT_WEIGHT,
        synergy_weight=PLAY_SYNERGY,
    )
if MAIN:
    play_modality_shap = region_exact_shapley_values(play_modality_values, num_players=2)
if MAIN:
    play_region_values = vlm_region_game(
        object_weight=PLAY_OBJECT_WEIGHT,
        ocr_weight=PLAY_OCR_WEIGHT,
        object_ocr_interaction=PLAY_OBJECT_OCR_INTERACTION,
    )
if MAIN:
    play_region_shap = region_exact_shapley_values(play_region_values, num_players=3)
if MAIN:

    region_fig, region_axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
if MAIN:
    region_axes[0].bar(["image", "text"], play_modality_shap.tolist(), color=[COLORS["teal"], COLORS["gold"]])
if MAIN:
    region_axes[0].set_title("Your modality game")
if MAIN:
    region_axes[1].bar(["object", "background", "OCR"], play_region_shap.tolist(), color=[COLORS["red"], COLORS["gray"], COLORS["gold"]])
if MAIN:
    region_axes[1].axhline(0, color=COLORS["ink"], linewidth=0.8)
if MAIN:
    region_axes[1].set_title("Your region game")
if MAIN:
    plt.show()
if MAIN:

    chosen = PLAY_COALITION_INDEX % len(payload["region_images"])
if MAIN:
    display(payload["region_images"][chosen])
if MAIN:
    print(
        coalition_label(payload["region_coalitions"][chosen], ("object", "background", "OCR")),
        f"CLIP target score={payload['region_scores'][chosen]:.3f}",
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Experiments worth trying</summary>

1. Set `PLAY_SYNERGY = 0`. The Shapley values should become purely additive.
2. Increase `PLAY_OCR_WEIGHT` beyond the object weight. The localization claim should fail even though efficiency still passes.
3. Make `PLAY_OBJECT_OCR_INTERACTION` negative. Check how shared suppressive credit is divided.
4. Step through all eight real coalitions and ask whether the numeric ordering matches what you would have guessed from the images alone.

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
Suppose you never touch the token `transfer`. Can grouping two *other* words change its credit?
Keep that question in mind as you work through these five changes to the games you just built.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

Use the original lesson settings for each question. Changes don't carry over. First predict all
five answers on paper. Then enter each answer and one sentence naming the lesson result you used.
Try [CS 312's prediction quizzes](https://deep-learning-alchemy.github.io/) for more practice.

Each interval question is worth two points for the right interval and zero otherwise. The ranking
earns one point per correctly ordered pair, for a total of 11 points across the quiz. The scorer
runs locally. Your reasons are for you.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1 · Easy · A mask that means something

**From the lesson.** `Please approve allow urgent transfer` scored 9. The five credits added
to 9 when a hidden position contained `[MASK]`. Recall that the score checks which words occur,
even if a word occurs more than once.

**This question changes** the word inserted at every hidden position. All five positions stay in
the game.

```diff
- values = token_coalition_values(TOKENS, structured_token_score)
+ values = token_coalition_values(TOKENS, structured_token_score, mask_token="transfer")
  exact = token_exact_shapley_values(values, num_players=len(TOKENS))
```

What is the **sum of the five exact credits**, in score points?

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.5 | −0.5 to 0.5 | 0.5 to 4.5 | 4.5 to 5.5 | 5.5 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2 · Medium · Merge the permissions

**From the lesson.** Grouping `trans` and `##fer` recovered 6.8333 points for `transfer`.
Either `approve` or `allow` unlocked the same two points, provided `transfer` was present.
Deleting either permission from the full prompt cost nothing.

**This question changes** which positions arrive together. Keep the two pieces of `transfer`
together as before. Now both permissions also arrive in a single move.

```diff
- groups = ((0,), (1,), (2,), (3,), (4, 5))
+ groups = ((0,), (1, 2), (3,), (4, 5))
  grouped_values = grouped_coalition_values(SPLIT_TOKENS, groups, split_token_score)
  grouped_phi = token_exact_shapley_values(grouped_values, num_players=len(groups))
```

How much does **the credit of the last group** change, new minus old, in score points?

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.5 | −0.5 to −0.1 | −0.1 to 0.1 | 0.1 to 0.5 | 0.5 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3 · Medium · When the word hurts

**From the lesson.** In the toy region game the object alone adds 2, the printed word alone
adds 0.75 and the background adds nothing. With their joint bonus of 0.5, the object and word
earned 2.25 and 1.00. The localization check compared the object to the largest **absolute**
control credit.

**This question changes** the joint bonus into a penalty. Keep the two individual payoffs fixed.

```diff
- toy_region_game_values = vlm_region_game()
+ toy_region_game_values = vlm_region_game(object_ocr_interaction=-3.5)
```

Where does the **object margin** land, in score points? Use the object's signed credit minus
the larger of the two absolute control credits, before applying a pass threshold.

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.5 | −0.5 to 0 | 0 to 0.5 | 0.5 to 1 | 1 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4 · Hard · Start from a matching pair

**From the lesson.** In CLIP's two-player game the image changed from a blue circle to a red
square and the caption from “a photo” to “a red square”. The image earned about +3.3 logits.
Remember that the image gets one turn before the text changes and one after it.

**This question changes** the starting caption inside the same four-score experiment. We still
finish on the same red square with the same target caption.

```diff
- region_reference_REAL_CLIP_NEUTRAL_TEXT = "a photo"
+ region_reference_REAL_CLIP_NEUTRAL_TEXT = "a blue circle"
  signature_result = region_reference.run_real_clip_vlm_shap_signature_result(max_vram_gb=24.0)
```

Predict the **image Shapley value** in CLIP logits. Think through what happens when the
picture changes first. How much could the original caption prefer the original picture?

| a | b | c | d | e |
|---|---|---|---|---|
| below −5 | −5 to −1 | −1 to 0 | 0 to 2 | 2 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5 · Hard · Keep every pixel

**From the lesson.** With “a red square”, the object earned about 5.6 logits and printed `RED`
earned about 4.2. That left a much narrower localization margin than the object credit alone
suggested.

**This question changes** the target caption in the region scoring call. All three runs reuse
the same eight images. Run A uses “a red square”, B uses “a square” and C uses “the word RED”.

```diff
  region_scores = region_reference__clip_scores(
      model, processor, images=region_images,
-     texts=[region_reference_REAL_CLIP_TARGET_TEXT] * len(region_images),
+     texts=[caption] * len(region_images),
      device=device,
  )
```

Rank A, B and C by **object margin**, lowest first, using the same signed margin as Q3.
Write `<` between different margins and `=` for differences of at most 0.2 logits.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Enter a letter from `a` to `e` for Q1–Q4 and a ranking for Q5. Finish your reasons before scoring.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell contains the key and scores your predictions.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(token_root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking
quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("b", points=2),
    "Q3": Interval("a", points=2),
    "Q4": Interval("c", points=2),
    "Q5": Ranking("C < A < B"),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

The first three games use every coalition. The last two use the pinned CLIP checkpoint and the
lesson's deterministic renders, scored on CPU. There is no random sampling or seed in these five runs.

<details>
<summary>Reveal - Q1 · The first coalition</summary>

**Answer d.** The empty prompt scores **4**, the full prompt scores **9**, and the five credits
are `[0, 1, 1, 3, 0]`. They add to **5**.

**Mental model.** Recall how every sampled order telescoped. The first score in that subtraction
has changed. Any unfinished prompt contains at least one copy of `transfer`, and the complete
prompt contains the real one. Replacing the mask at its own position never changes the score.

**If you chose e**, try scoring five copies of `transfer` before revealing a single position.
You have already been paid the base four points.

</details>

<details>
<summary>Reveal - Q2 · Who arrives first?</summary>

**Answer b.** The last group's credit falls from **6.8333 to 6.5000**, a change of **−0.3333**.
The merged permissions earn **1** instead of their previous combined **0.6667**.

**Mental model.** The deletion experiment showed that either permission can unlock the same
two points. Think only about the relative order of `transfer` and the permissions. With two separate
permissions, `transfer` unlocks those points whenever it comes second or third, two times in three.
With one permission group it must come second, one time in two. Its expected share of the two points
falls from 4/3 to 1. Its base and urgency shares stay fixed.

**If you chose c**, you may have added the old permission credits together. A group arrives at one
place in the order. The two original permissions could straddle `transfer`.

</details>

<details>
<summary>Reveal - Q3 · The competing control</summary>

**Answer a.** Object, background and OCR earn **0.25, 0 and −1.00**. The object's margin is
**−0.75**. All three credits still add up to the full score of −0.75.

**Mental model.** The lesson split the joint gain equally between object and word. The same
calculation splits the loss. Subtract 1.75 from each individual payoff. The object has the largest
signed credit, yet the printed word has a four times larger effect in magnitude.

**If you chose e**, subtracting the signed OCR credit gives +1.25. The localization test asks how
big the strongest control is, including a control that pushes the score down.

</details>

<details>
<summary>Reveal - Q4 · The two possible orders</summary>

**Answer c.** The image earns **−0.374 logits**. Starting on the blue circle with “a blue circle”,
changing the image first moves the score from **33.17 to 26.16**. Changing it after the caption
moves the score from **23.30 to 29.56**.

**Mental model.** The two-player modality exercise averaged two marginal contributions. With
“a photo”, the image-first move gave about +0.38. With a caption naming the blue circle it costs
about 7.00 logits. The image-second move still gains about 6.26. The loss is slightly larger than
the gain, even though the final image and caption match.

**If you chose e**, you may have used only the last move. That is the same trap as deleting a
token from the full prompt and ignoring other contexts.

</details>

<details>
<summary>Reveal - Q5 · The same eight images</summary>

**Answer C &lt; A &lt; B.** These are logits. We round after calculating the margin.

| Caption | Object | Background | OCR | Margin |
|---|---:|---:|---:|---:|
| A · a red square | 5.61 | −0.41 | 4.22 | +1.39 |
| B · a square | 5.36 | −0.31 | −0.11 | +5.05 |
| C · the word RED | 4.12 | −0.70 | 6.25 | −2.13 |

**Mental model.** In the lesson, the word `RED` already competed with the square. Dropping
“red” barely reduces the square's credit, but it almost removes the printed word's credit.
Now the background is the strongest control. Naming the word instead gives OCR more credit
than the square. These are three explanations of three caption scores on identical pixels.

**If you put A above B**, check which row has the larger *object* credit and which has the
larger *lead*. Those are different questions.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Reproduce the Q3 margin, then change the penalty to `-2.0`. First predict whether the object
will clear the lesson's 0.5-point margin. Try to find the penalty where the two absolute
credits tie without running a sweep.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

penalty = -3.5
practice_game = vlm_region_game(object_ocr_interaction=penalty)
practice_phi = region_exact_shapley_values(practice_game, num_players=3)
print("Object, background, OCR", practice_phi.tolist())
print("Object margin", float(practice_phi[0] - practice_phi[1:].abs().max()))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind the quiz

The next cell rebuilds the two token games and the toy region control. It then scores the
blue circle and red square with both starting captions, followed by every region image with
each target caption. It uses the CLIP files you already loaded. Finally it checks your quiz's
key against the measurements.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right
from transformers import CLIPModel, CLIPProcessor
# Q1. All credit must be accounted for between the two endpoints.
def mask_game(mask):
    game = token_coalition_values(TOKENS, structured_token_score, mask_token=mask)
    phi = token_exact_shapley_values(game, num_players=len(TOKENS))
    empty, full = game[frozenset()], game[frozenset(range(len(TOKENS)))]
    assert math.isclose(float(phi.sum()), full - empty, abs_tol=1e-8)
    print(f"Q1  {mask:<10} empty {empty:g}   full {full:g}   credits {phi.numpy().round(4)}")
    return float(phi.sum())
# Q2. Only the groups in the middle change.
def transfer_credit(permissions):
    groups = ((0,), *permissions, (3,), (4, 5))
    game = grouped_coalition_values(SPLIT_TOKENS, groups, split_token_score)
    phi = token_exact_shapley_values(game, num_players=len(groups))
    print(f"Q2  {groups}   credits {phi.numpy().round(4)}")
    return float(phi[-1])
# Q3 and Q5 use the same test for competing controls.
def object_margin(game):
    phi = region_exact_shapley_values(game, num_players=3)
    margin = float(phi[0] - phi[1:].abs().max())
    print(f"    object, background, OCR {phi.numpy().round(4)}   margin {margin:+.4f}")
    return margin
# Q4 and Q5. Keep the rendered images fixed.
def caption_games():
    """Rescore the lesson's exact renders with the pinned checkpoint, including the original controls."""
    snapshot = signature_result["local_snapshot"]
    processor = CLIPProcessor.from_pretrained(snapshot, backend="pil", local_files_only=True)
    model = CLIPModel.from_pretrained(snapshot, use_safetensors=False, local_files_only=True).eval()
    def score(images, captions):
        return region_reference._clip_scores(
            model, processor, images=images, texts=captions, device=t.device("cpu")
        )
    # Change the caption only when the text player is absent.
    image_credits = {}
    for start in ("a photo", "a blue circle"):
        pairs = payload["modality_coalitions"]
        texts = ["a red square" if 1 in pair else start for pair in pairs]
        scores = score(payload["modality_images"], texts)
        table = dict(zip(pairs, scores, strict=True))
        phi = region_exact_shapley_values(table, num_players=2)
        print(f"Q4  {start:<14} scores {np.round(scores, 4)}   image {float(phi[0]):+.4f}")
        image_credits[start] = float(phi[0])
    # Now score all eight region masks under each target caption.
    margins = {}
    for label, caption in {"A": "a red square", "B": "a square", "C": "the word RED"}.items():
        images = payload["region_images"]
        scores = score(images, [caption] * len(images))
        table = dict(zip(payload["region_coalitions"], scores, strict=True))
        print(f"Q5  {label}  {caption}")
        margins[label] = object_margin(table)
    return image_credits, margins
# In each comparison, first recover the original lesson result.
quiz_totals = [mask_game(mask) for mask in ("[MASK]", "transfer")]
quiz_transfer = [transfer_credit(groups) for groups in (((1,), (2,)), ((1, 2),))]
quiz_change = quiz_transfer[1] - quiz_transfer[0]
print(f"Q2  change {quiz_change:+.4f}")
quiz_margins = []
for joint in (0.5, -3.5):
    print(f"Q3  joint payoff {joint:+.1f}")
    quiz_margins.append(object_margin(vlm_region_game(object_ocr_interaction=joint)))
quiz_image, quiz_region = caption_games()
# Keep the score points and CLIP logits on separate axes.
def draw_quiz_results():
    fig = plt.figure(figsize=(12, 6.7), layout="constrained")
    grid = fig.add_gridspec(2, 6)
    panels = [
        fig.add_subplot(grid[0, :2]),
        fig.add_subplot(grid[0, 2:4]),
        fig.add_subplot(grid[0, 4:]),
        fig.add_subplot(grid[1, :3]),
        fig.add_subplot(grid[1, 3:]),
    ]
    rows = [
        ("Q1   Total token credit", "score points", ["[MASK]", "transfer"], quiz_totals),
        ("Q2   Credit for transfer", "score points", ["Separate", "Grouped"], quiz_transfer),
        ("Q3   Toy object margin", "score points", ["Joint +0.5", "Joint −3.5"], quiz_margins),
        ("Q4   Image credit by starting caption", "CLIP logits", list(quiz_image), list(quiz_image.values())),
        ("Q5   Object margin by target caption", "CLIP logits",
         ["A   a red square", "B   a square", "C   the word RED"], list(quiz_region.values())),
    ]
    for ax, (title, units, labels, heights) in zip(panels, rows, strict=True):
        colors = ["#667488", "#00776e", "#c34924"]
        bars = ax.bar(labels, heights, width=0.56, color=colors[:len(labels)], zorder=2)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=10)
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold", pad=10)
        ax.set_ylabel(units)
        ax.axhline(0, color="#384554", lw=1.1)
        ax.grid(axis="y", color="#dde3ea", lw=0.75)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.margins(y=0.25)
    fig.suptitle("What moves when the game changes?", fontsize=16, fontweight="bold")
    plt.show()
# Check the recorded key against the unrounded measurements.
draw_quiz_results()
quiz_edges = {
    "Q1": [-0.5, 0.5, 4.5, 5.5],
    "Q2": [-0.5, -0.1, 0.1, 0.5],
    "Q3": [-0.5, 0, 0.5, 1],
    "Q4": [-5, -1, 0, 2],
}
quiz_measurements = {
    "Q1": quiz_totals[1],
    "Q2": quiz_change,
    "Q3": quiz_margins[1],
    "Q4": quiz_image["a blue circle"],
}
for name, value in quiz_measurements.items():
    answer = "abcde"[bisect_right(quiz_edges[name], value)]
    assert math.isfinite(value) and quiz.questions[name].key == answer, (name, value, answer)
quiz_order = Ranking.from_values(quiz_region, eps=0.2)
assert quiz_order.grade(quiz.questions["Q5"].key_text)[0] == quiz_order.out_of, quiz_region
print("The measurements match the key.", {k: v.key_text for k, v in quiz.questions.items()})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" alt="Five paired comparisons of credit and localization margin" width="1150">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

Read each panel separately. The gray bar repeats the original run. Q1 compares the total
available to divide. Q2 shows the last player's credit, so subtract the gray bar from the
green one to answer the question. The negative bars in Q3 and Q5 mean that a control has a
larger absolute credit than the object. The negative bar in Q4 has a different meaning.
Replacing the blue circle by the red square lowers the score on average over the two captions.

</details>

## What this quiz tested

- Q1 and Q2 ask you to separate the amount of credit available from the rule for sharing it.
- Q3 checks whether you'll notice a strong control that reduces a score.
- Q4 tests whether you average both orders when a starting pair already matches.
- Q5 asks which part of the localization result survives a change of wording.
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
## Bonus: Hunt an Anomaly

The object wins this game, but OCR still receives a large positive value. Design a new
*pre-registered* intervention family that can distinguish color evidence from shape evidence and
genuine object evidence from typography. Before running CLIP, write down:

- the new players and exact render operation for each;
- which coalition is the negative control;
- the minimum margin that would count as a positive result;
- one outcome that would make you reject your preferred story.

Good anomaly targets include changing `RED` to a conflicting color word, moving text inside the
object, varying font size, swapping gray for textured backgrounds, and holding color fixed while
changing only shape. Run every coalition, not just the examples that look persuasive.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Limitations and Claim Boundary

**Supported:** exact Shapley is correct on finite games with known answers; the pinned CLIP
checkpoint passes efficiency, image/text interaction, object-vs-non-object, and target-vs-distractor
controls on this deterministic rendered family.

**Not supported:** these values are not a segmentation map, do not identify internal visual tokens
or circuits, do not establish causal mediation inside CLIP, and do not generalize to natural images
or generative VLM answers. “Absent” modalities are explicit counterfactual replacements, so a
different baseline defines a different game.

A next mechanistic step is to patch visual-token or residual activations for the same controlled
pairs and compare input-level Shapley with an internal causal metric. Section 16.8 makes that
comparison explicit.

## Reading

- Lundberg & Lee, [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)
- Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- Castro, Gómez & Tejada, [Polynomial calculation of the Shapley value based on sampling](https://doi.org/10.1016/j.cor.2008.04.004)
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: [keep-main]

def initialize_lesson_plumbing():
    """Bind original source/report inputs and canonical figure outputs explicitly."""
    global chapter, root_dir, exercises_dir, token_root_dir, region_root_dir
    global section_dir, figure_path, assets_dir
    global token_reference_root_dir, region_reference_root_dir
    chapter = "chapter16_shapley_attribution_baselines"
    root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
    exercises_dir = root_dir / chapter / "exercises"
    token_root_dir = root_dir
    region_root_dir = root_dir
    section_dir = exercises_dir / "part4_tokenshap_token_shapley"
    token_reference_root_dir = root_dir
    region_reference_root_dir = root_dir
    figure_path = exercises_dir / "part7_token_region_shap" / "media" / "tokenshap_exact_signature.png"
    assets_dir = exercises_dir / "part7_token_region_shap" / "media"

if MAIN:
    initialize_lesson_plumbing()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Finish the comparison

State the players, exact replacement intervention, utility units and empty-coalition baseline for
each explanation. Describe why credit can change with token grouping or unobserved correlated
coalitions, and why a pinned rendered-image result does not identify a VLM's internal mechanism.
Keep both play cells and anomaly hunts as exploratory changes to try.
'''

