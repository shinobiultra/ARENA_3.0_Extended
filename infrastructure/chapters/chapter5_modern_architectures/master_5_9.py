# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "The toy router",
        "icon": "1-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Real embeddings",
        "icon": "2-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Inside a function-calling model",
        "icon": "3-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Evaluating a specialist model",
        "icon": "4-circle-fill",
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
# [5.9] Embedding, Function-Calling and Specialist Models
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
A user says `weather in Tokyo`, and your assistant has three tools: `get_weather`, `create_calendar_event` and
`play_music`. Picking the nearest tool is easy. The harder request is `weather or music`. A router that always calls
something will pick one at random; a good one notices the tie and makes **no call**.

| request | weather | calendar | music | right action |
|---|---:|---:|---:|---|
| `weather in Tokyo` | 1.00 | 0.00 | 0.00 | `get_weather` |
| `tell me a joke` | 0.00 | 0.00 | 0.00 | no call |
| `weather or music` | 0.71 | 0.00 | 0.71 | no call |

That table comes from a three-word toy, where every number can be checked by hand. Then we do it for real.
[EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m) routes 30 written requests to six tools at
**87%** and abstains on **all 10** requests that need no tool, with gates chosen on separate development requests.
[FunctionGemma](https://huggingface.co/google/functiongemma-270m-it), a 270M model trained to write function calls,
picks the right tool for **23 of 30** of the same requests, mostly by reading the tools' *names*. Adding half of one
direction to its residual stream at layer 11 turns **13 of 24** music requests into weather calls. A random direction
of the same length turns none into weather calls; it sends all 24 to `set_timer` instead. Finally, a medical
fine-tune of Gemma 3 4B, MedGemma, beats its base model on 600 medical exam questions by **11.7** points (52.2% against
40.5%), and the lead survives three shuffled answer orders (7.5 to 10.2 points) and a contamination probe.

**In this section you will:**

- route requests to tools by embedding similarity, and teach the router when not to call;
- find which schema tokens a function-calling model reads to choose a tool, and steer its choice with one direction,
  checked against a random direction of the same length and the reverse push;
- design a fair test of whether a medical fine-tune knows more than its base model, with controls that catch
  answer-order and contamination artefacts, scoring answer letters only.

**Prerequisites:** [1.2] Intro to Mech Interp.

**Setup:** about 2.5 minutes on a CUDA GPU with 10 GB (2 min 25 s and 9.5 GB peak on an RTX 5090 Laptop). It downloads about 19 GB:
EmbeddingGemma (1.2 GB), FunctionGemma (0.5 GB), MedGemma 4B and Gemma 3 4B (8.6 GB each) and a slice of MedMCQA. All
four models are gated, so accept the Gemma licences on Hugging Face and log in first. Without a GPU, Parts 1 to 3 run
on the CPU (Part 3 slowly), and Part 4 and quiz question 5 are skipped.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The toy router

Three tools, three axes and a fixed lexicon, so every score is known in advance. You build pooling, cosine
similarity, a router that can abstain, and the report that keeps tool errors and unwanted calls apart.

> ##### Learning Objectives
>
> - Implement padding-safe mean pooling and cosine similarity
> - Implement a router that abstains on weak or tied evidence and respects which tools are available
> - Measure tool accuracy, abstention accuracy and hallucination rate separately

### 2️⃣ Real embeddings

The same router on EmbeddingGemma, with six tools and 40 written test requests. You choose the gates on development
requests, test them against a shuffled-description control and an always-call baseline, and shrink the embedding
from 768 to 128 dimensions.

> ##### Learning Objectives
>
> - Embed queries and tool descriptions with Matryoshka truncation
> - Choose abstention gates on development data and report them on held-out requests
> - Measure how much routing survives as the embedding shrinks

### 3️⃣ Inside a function-calling model

FunctionGemma reads JSON tool declarations and writes a call. You score its choice, attribute it to schema tokens,
and steer it with a difference of means.

> ##### Learning Objectives
>
> - Score a model's tool choice by the log-probability of each tool's name
> - Attribute a choice to schema tokens with gradient × input, and check it by ablation
> - Find a tool-choice direction and steer with it, against a random direction and the reverse push

### 4️⃣ Evaluating a specialist model

MedGemma 4B against Gemma 3 4B on multiple-choice medical exam questions. Nothing generates medical text: only the
answer letter is scored.

> ##### Learning Objectives
>
> - Write an evaluation's claims and its controls before running it
> - Implement an answer-order control, a paired bootstrap and a contamination probe
> - Decide which claims the evidence supports

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how gates, embedding size, steering strength and tool names change a router or a model's choice
> - Predict whether a specialist's advantage survives a control

### ☆ Bonus

Does FunctionGemma read a tool's name or its description? And what this lesson doesn't show.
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

import gc

import random

import re

import sys

import time

from dataclasses import dataclass, replace

from pathlib import Path

if MAIN:
    import matplotlib.pyplot as plt

if MAIN:
    import pandas as pd

import torch as t

if MAIN:
    from IPython.display import display

chapter = "chapter5_modern_architectures"

root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())

section_dir = root_dir / chapter / "exercises" / "part9_specialist_models"

for path in [root_dir, root_dir / chapter / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

import part9_specialist_models.tests as tests

import part9_specialist_models.utils as utils

if MAIN:
    device = "cuda" if t.cuda.is_available() else "cpu"

if MAIN:
    RUN_SPECIALIST = t.cuda.is_available()

if MAIN:
    if not RUN_SPECIALIST:
        print("No CUDA GPU found: Parts 1 to 3 run on the CPU, and Part 4's two 4B models are skipped.")

if MAIN:
    assets_dir = section_dir / "media"

if MAIN:
    assets_dir.mkdir(exist_ok=True)

if MAIN:
    print(f"torch={t.__version__} | device={device}")

EMBEDDINGGEMMA = ("google/embeddinggemma-300m", "57c266a740f537b4dc058e1b0cda161fd15afa75")

FUNCTIONGEMMA = ("google/functiongemma-270m-it", "39eccb091651513a5dfb56892d3714c1b5b8276c")

MEDGEMMA = ("google/medgemma-4b-it", "290cda5eeccbee130f987c4ad74a59ae6f196408")

GEMMA3 = ("google/gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767")


@dataclass(frozen=True)
class RouterReport:
    overall_accuracy: float
    tool_accuracy: float
    abstention_accuracy: float
    hallucination_rate: float

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The toy router
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A lexicon you can check by hand

The toy encoder has three named axes: weather, calendar and music. Each tool is one axis. Each trigger word in a short
lexicon points exactly along one axis, and every other word is the zero vector. So you can work out every similarity
below with a pencil, and any surprise is a bug in your code, not in the encoder.

The last four requests need no call: two mention no tool at all, and two give equal evidence for two tools.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

TOY_TOOLS = ["get_weather", "create_calendar_event", "play_music"]

TOY_NO_CALL = len(TOY_TOOLS)

TOY_LABELS = TOY_TOOLS + ["NO_CALL"]

TOY_TOOL_EMBEDDINGS = t.eye(3)

TOKEN_VECTORS = {
    **{word: [1.0, 0.0, 0.0] for word in ["weather", "forecast", "temperature", "rain"]},
    **{word: [0.0, 1.0, 0.0] for word in ["calendar", "meeting", "schedule", "appointment", "event"]},
    **{word: [0.0, 0.0, 1.0] for word in ["music", "song", "playlist", "album", "play"]},
}

TOY_REQUESTS = [
    ("weather in tokyo", 0),
    ("will it rain in osaka", 0),
    ("temperature for sapporo", 0),
    ("show the kyoto forecast", 0),
    ("schedule lunch tomorrow", 1),
    ("add a meeting friday", 1),
    ("create a calendar event", 1),
    ("book a dentist appointment", 1),
    ("play blue train", 2),
    ("start my focus playlist", 2),
    ("put on some music", 2),
    ("play the album kind of blue", 2),
    ("tell me a joke", 3),
    ("explain photosynthesis", 3),
    ("weather or music", 3),
    ("calendar or playlist", 3),
]


def toy_token_vectors(requests: list[str]) -> tuple[t.Tensor, t.Tensor]:
    """Padded token vectors and an attention mask from exact lexicon matches."""
    tokenized = [re.findall(r"[a-z]+", request.lower()) for request in requests]
    max_length = max(map(len, tokenized))
    embeddings = t.zeros((len(requests), max_length, 3))
    attention_mask = t.zeros((len(requests), max_length), dtype=t.long)
    for row, tokens in enumerate(tokenized):
        attention_mask[row, : len(tokens)] = 1
        for column, token in enumerate(tokens):
            embeddings[row, column] = t.tensor(TOKEN_VECTORS.get(token, [0.0, 0.0, 0.0]))
    return embeddings, attention_mask


if MAIN:
    toy_texts = [request for request, _ in TOY_REQUESTS]
    toy_labels = t.tensor([label for _, label in TOY_REQUESTS])
    display(pd.DataFrame({"request": toy_texts, "right action": [TOY_LABELS[i] for i in toy_labels.tolist()]}))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mean_pool_embeddings`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 8 minutes on this exercise.
> ```

A request becomes one vector by averaging its token vectors. Token embeddings have shape `(batch, seq, dim)` and the
attention mask `(batch, seq)`, with 1 for real tokens and 0 for padding. Padding exists only so requests of different
lengths fit in one tensor, so it must count in neither the sum nor the denominator.

'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def mean_pool_embeddings(token_embeddings: t.Tensor, attention_mask: t.Tensor) -> t.Tensor:
    """Mean of the token vectors at unmasked positions, shape (batch, dim)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mask = attention_mask.to(device=token_embeddings.device, dtype=token_embeddings.dtype)
    summed = (token_embeddings * mask.unsqueeze(-1)).sum(dim=1)
    return summed / mask.sum(dim=-1, keepdim=True).clamp_min(1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mean_pool_embeddings(mean_pool_embeddings)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Multiply by `mask.unsqueeze(-1)`, sum over the sequence, and divide by `mask.sum(-1, keepdim=True)`, clamped to at
least 1 so an all-padding row doesn't divide by zero.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cosine_similarity_matrix`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

For a request embedding $q_i$ and a tool embedding $s_j$, the score is

$$S_{ij} = \frac{q_i \cdot s_j}{\lVert q_i \rVert \, \lVert s_j \rVert}.$$

Normalizing stops a long tool vector from winning just because it is long. Return the `(n_queries, n_candidates)`
matrix.

'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def cosine_similarity_matrix(query_embeddings: t.Tensor, candidate_embeddings: t.Tensor) -> t.Tensor:
    """Cosine similarity of every query with every candidate, shape (n_queries, n_candidates)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    queries = query_embeddings / query_embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    candidates = candidate_embeddings / candidate_embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return queries @ candidates.T
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cosine_similarity_matrix(cosine_similarity_matrix)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Divide each row by its norm (clamped away from zero, since an all-zero request is possible here), then take
`queries @ candidates.T`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Abstain when the evidence is weak or tied

Nearest-neighbour search always returns something. A router needs a way to say no. It calls the best tool only when
two things hold: the best score is at least `threshold` (there is evidence for a tool), and the best score leads the
runner-up by at least `min_margin` (the evidence points to one tool).

Some tools may be unavailable for a request, for example because the user hasn't granted a permission. Remove them
before taking the top two, so an unavailable tool can neither win nor make a tie.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `route_with_abstention`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12 minutes on this exercise.
> ```

Return one prediction per request: a tool index, or `no_call_id`. `allowed_tools`, if given, is a boolean mask of shape
`(n_tools,)` or `(n_requests, n_tools)`. Don't change the caller's `similarity` tensor.

'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def route_with_abstention(
    similarity: t.Tensor,
    *,
    threshold: float,
    min_margin: float,
    no_call_id: int,
    allowed_tools: t.Tensor | None = None,
) -> t.Tensor:
    """The best tool per request, or `no_call_id` when the top score or the top-two margin is too small."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = similarity.clone()
    if allowed_tools is not None:
        allowed = allowed_tools.to(device=scores.device, dtype=t.bool).expand_as(scores)
        scores = scores.masked_fill(~allowed, -t.inf)
    top_values, top_indices = scores.topk(k=2, dim=-1)
    confident = top_values[:, 0] >= threshold
    unambiguous = (top_values[:, 0] - top_values[:, 1]) >= min_margin
    return t.where(confident & unambiguous, top_indices[:, 0], t.full_like(top_indices[:, 0], no_call_id))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_route_with_abstention(route_with_abstention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Clone the scores, `masked_fill` the unavailable tools with `-inf`, and take `topk(2)`. Then use `t.where` to pick
between the top index and `no_call_id`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Count the two kinds of error separately

A router can fail in two ways: it can call the wrong tool, or call a tool when none was wanted. A single accuracy
mixes them. If 90% of your requests need a tool, a router that never abstains still scores 90%. So split the rows by
their **label**: tool accuracy on rows that need a tool, abstention accuracy on rows that need no call, and the
hallucination rate, the share of no-call rows where the router called something anyway.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `routing_report`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 8 minutes on this exercise.
> ```

Return a `RouterReport` with overall accuracy, tool accuracy, abstention accuracy and hallucination rate.

'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def routing_report(predictions: t.Tensor, labels: t.Tensor, *, no_call_id: int) -> RouterReport:
    """Tool accuracy, abstention accuracy and hallucination rate, each on its own slice of the labels."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    tool = labels.ne(no_call_id)
    correct = predictions.eq(labels)
    return RouterReport(
        overall_accuracy=correct.float().mean().item(),
        tool_accuracy=correct[tool].float().mean().item(),
        abstention_accuracy=correct[~tool].float().mean().item(),
        hallucination_rate=predictions[~tool].ne(no_call_id).float().mean().item(),
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_routing_report(routing_report)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Build the two masks from `labels`, not from `predictions`: a router that never predicts `no_call_id` must still be
scored on the no-call rows.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Run the toy router

Two controls run next to the router. The **shuffled schema** keeps the tool names in place but rotates which axis
belongs to which tool, the bug you get when scores come from one tool list and names from another. The **always-call**
baseline takes the best tool every time, with no gates.

**Make a prediction first:** with `threshold=0.60` and `min_margin=0.15`, does `weather or music` get a call, or does
the router abstain? And what is the always-call baseline's hallucination rate on the four no-call rows?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    toy_tokens, toy_mask = toy_token_vectors(toy_texts)
    toy_queries = mean_pool_embeddings(toy_tokens, toy_mask)
    toy_similarity = cosine_similarity_matrix(toy_queries, TOY_TOOL_EMBEDDINGS)
    toy_predictions = route_with_abstention(toy_similarity, threshold=0.60, min_margin=0.15, no_call_id=TOY_NO_CALL)
    toy_router = routing_report(toy_predictions, toy_labels, no_call_id=TOY_NO_CALL)

    toy_shuffled_similarity = cosine_similarity_matrix(toy_queries, TOY_TOOL_EMBEDDINGS[[1, 2, 0]])
    toy_shuffled = routing_report(
        route_with_abstention(toy_shuffled_similarity, threshold=0.60, min_margin=0.15, no_call_id=TOY_NO_CALL),
        toy_labels,
        no_call_id=TOY_NO_CALL,
    )
    toy_always = routing_report(toy_similarity.argmax(dim=-1), toy_labels, no_call_id=TOY_NO_CALL)

    top2 = toy_similarity.topk(2, dim=-1).values
    display(
        pd.DataFrame(
            {
                "request": toy_texts,
                "right action": [TOY_LABELS[i] for i in toy_labels.tolist()],
                "router": [TOY_LABELS[i] for i in toy_predictions.tolist()],
                "top score": top2[:, 0].round(decimals=2).tolist(),
                "margin": (top2[:, 0] - top2[:, 1]).round(decimals=2).tolist(),
            }
        )
    )
    display(
        pd.DataFrame(
            [
                {"run": "router", **toy_router.__dict__},
                {"run": "shuffled schema", **toy_shuffled.__dict__},
                {"run": "always call", **toy_always.__dict__},
            ]
        ).round(2)
    )

    fig, (ax_heat, ax_bars) = plt.subplots(1, 2, figsize=(13, 6), width_ratios=[1.4, 1], constrained_layout=True)
    image = ax_heat.imshow(toy_similarity.numpy(), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax_heat.set_xticks(range(3), TOY_TOOLS, rotation=15, ha="right")
    ax_heat.set_yticks(range(len(toy_texts)), [f"{r}  →  {TOY_LABELS[p]}" for r, p in zip(toy_texts, toy_predictions.tolist())])
    for row in range(toy_similarity.shape[0]):
        for column in range(3):
            value = toy_similarity[row, column].item()
            ax_heat.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                         color="white" if value > 0.55 else "#17202a")
    ax_heat.set_title("Request-to-tool cosine similarity, and the router's action", loc="left")
    fig.colorbar(image, ax=ax_heat, fraction=0.03)
    runs = ["router", "shuffled schema", "always call"]
    reports = [toy_router, toy_shuffled, toy_always]
    x = t.arange(3).numpy()
    ax_bars.bar(x - 0.2, [r.tool_accuracy for r in reports], 0.4, label="tool accuracy (12 rows)", color="#2a6f97")
    ax_bars.bar(x + 0.2, [r.hallucination_rate for r in reports], 0.4, label="hallucination rate (4 rows)", color="#d18f00")
    ax_bars.set_xticks(x, runs)
    ax_bars.set(ylim=(0, 1.1), title="Two kinds of error, two denominators")
    ax_bars.legend(loc="upper center", frameon=False)
    plt.show()

    assert (toy_router.tool_accuracy, toy_router.abstention_accuracy) == (1.0, 1.0)
    assert toy_shuffled.tool_accuracy == 0.0 and toy_always.hallucination_rate == 1.0

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_router.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

`weather or music` scores 0.71 for both tools. 0.71 clears the 0.60 threshold, but the margin is 0.00, so the router
abstains. The two unrelated requests abstain for the other reason: their top score is 0.00. So the router gets tool
accuracy 1.00 and abstention accuracy 1.00.

The shuffled schema gets every tool row wrong (tool accuracy 0.00), yet its abstention accuracy is still 1.00:
abstention only looks at the size of the top scores, not which tool they belong to. So a perfect abstention score
tells you nothing about whether the right tool is being called. The always-call baseline gets every tool row right and
calls a tool on all four no-call rows, a hallucination rate of 1.00, which a single accuracy of 0.75 would hide.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Anomaly hunting

The toy is exact, so its failures are easy to read. Run the three requests below. Which one does the router get wrong,
and why? Look for a synonym the lexicon doesn't know, a request with two intents where one word repeats, and a request
that implies tools without naming any trigger word.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    anomaly_requests = ["umbrella conditions in kobe", "play music and check weather", "reserve time for a concert"]
    anomaly_tokens, anomaly_mask = toy_token_vectors(anomaly_requests)
    anomaly_similarity = cosine_similarity_matrix(mean_pool_embeddings(anomaly_tokens, anomaly_mask), TOY_TOOL_EMBEDDINGS)
    anomaly_predictions = route_with_abstention(anomaly_similarity, threshold=0.60, min_margin=0.15, no_call_id=TOY_NO_CALL)
    display(
        pd.DataFrame(
            {
                "request": anomaly_requests,
                "scores": anomaly_similarity.round(decimals=2).tolist(),
                "router": [TOY_LABELS[i] for i in anomaly_predictions.tolist()],
            }
        )
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

`umbrella conditions in kobe` is a weather request, but no word is in the lexicon, so every score is 0 and the router
abstains: a false abstention. `play music and check weather` has two music words and one weather word, so music wins
by a margin of 0.45 and the router calls `play_music`, silently dropping half the request. `reserve time for a concert`
implies a calendar entry and maybe music, but uses no trigger word, so it also abstains.

Don't fix these by lowering the threshold until they pass: that trades false abstentions for unwanted calls. A real
encoder knows that "umbrella" is about weather, which is what Part 2 is for. The two-intent request is harder: a
nearest-tool router can only ever pick one tool.
</details>

**Summary.** A router is pooling, cosine similarity and two gates. Count tool errors and unwanted calls on separate
rows, and run two controls: a shuffled schema, which breaks tool choice but not abstention, and always-call, which
keeps tool choice but hallucinates on every no-call row.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Real embeddings
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## EmbeddingGemma and six tools

[EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m) is a 300M-parameter encoder built from Gemma 3.
It mean-pools its last hidden states, as you just did, and projects them to 768 dimensions. It was trained with
**Matryoshka representation learning**: the loss is applied to the first 512, 256 and 128 coordinates as well as all
768, so a prefix of the vector is meant to be a usable embedding on its own. It also expects a prompt in front of the
text: queries get `task: search result | query: ` and documents `title: none | text: `.
`sentence-transformers` adds these for you in `encode_query` and `encode_document`.

Each tool becomes a document, its name and description. The requests are written to sound natural, not to contain
trigger words: "will I need an umbrella in Osaka tomorrow", "ring in twenty minutes so I check the oven". There are
20 development requests and 40 test requests. Each set has 6 tools' worth of tool requests plus requests that need no
call (5 in dev, 10 in test).

You need to accept the Gemma licence on Hugging Face and be logged in (`hf auth login`) for this part.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBEDDINGGEMMA[0], revision=EMBEDDINGGEMMA[1], device=device)
    NO_CALL_ID = len(utils.TOOL_NAMES)
    LABEL_NAMES = utils.TOOL_NAMES + [utils.NO_CALL]
    dev_texts = [request for request, _ in utils.DEV_REQUESTS]
    test_texts = [request for request, _ in utils.TEST_REQUESTS]
    dev_labels = t.tensor([LABEL_NAMES.index(label) for _, label in utils.DEV_REQUESTS])
    test_labels = t.tensor([LABEL_NAMES.index(label) for _, label in utils.TEST_REQUESTS])
    tool_documents = [f"{name}: {description}" for name, description in utils.TOOLS.items()]
    display(pd.DataFrame({"tool": utils.TOOL_NAMES, "document": tool_documents}))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `embed`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Encode `texts` as queries (`kind="query"`) or documents (`kind="document"`), keep the first `dim` coordinates and
renormalize each row to length 1. Return a float tensor of shape `(len(texts), dim)`.

'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def embed(model, texts: list[str], *, dim: int, kind: str) -> t.Tensor:
    """Unit-length embeddings of `texts`, truncated to their first `dim` coordinates."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    encode = model.encode_query if kind == "query" else model.encode_document
    vectors = t.as_tensor(encode(list(texts), convert_to_tensor=True)).float()[:, :dim]
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_embed(embed)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`model.encode_query(texts, convert_to_tensor=True)` returns the full 768-dimensional vectors. Slice `[:, :dim]`
**before** normalizing: a slice of a unit vector is shorter than 1.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Choose the gates on development requests

The toy's gates came from the construction. Real scores are much smaller (a good match here scores about 0.3 to 0.45,
and an unrelated request under 0.15), so the gates have to be chosen from data. Choose them on the development
requests only, then report the test requests once. If you tune on the test set, your test numbers measure how well
you tuned, not how well the router works.

What should the gates maximize? Not overall accuracy: with 15 tool rows and 5 no-call rows, never abstaining already
scores 75%. Maximize the mean of tool accuracy and abstention accuracy, so each kind of error counts equally.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `calibrate_gates`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Try every pair of `thresholds` × `margins` with your `route_with_abstention`, and return the `(threshold, margin)` pair,
as floats, that maximizes the mean of tool accuracy and abstention accuracy on these rows.

Usually many pairs tie. Pick the one closest to the middle of the tied pairs (the pair nearest their mean), so the
gates sit as far as possible from the development rows' decision edges.

'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def calibrate_gates(
    similarity: t.Tensor, labels: t.Tensor, *, no_call_id: int, thresholds: t.Tensor, margins: t.Tensor
) -> tuple[float, float]:
    """The (threshold, min_margin) pair that maximizes balanced routing accuracy on these rows."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    tool = labels.ne(no_call_id)
    scored = []
    for threshold in thresholds.tolist():
        for margin in margins.tolist():
            predictions = route_with_abstention(similarity, threshold=threshold, min_margin=margin, no_call_id=no_call_id)
            tool_accuracy = predictions[tool].eq(labels[tool]).float().mean().item()
            abstention_accuracy = predictions[~tool].eq(no_call_id).float().mean().item()
            scored.append((threshold, margin, (tool_accuracy + abstention_accuracy) / 2))
    best = max(score for _, _, score in scored)
    tied = t.tensor([[threshold, margin] for threshold, margin, score in scored if score >= best - 1e-9])
    choice = tied[(tied - tied.mean(dim=0)).norm(dim=-1).argmin()]
    return float(choice[0]), float(choice[1])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_calibrate_gates(calibrate_gates, route_with_abstention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Collect `(threshold, margin, score)` for every pair. Keep the pairs within `1e-9` of the best score as a `(k, 2)`
tensor, and return the row with the smallest distance to its mean.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Route the test requests

The same two controls as in Part 1. **Shuffled descriptions** gives each tool another tool's description, keeping
the names. **Always call** takes the best tool every time. Both use the gates you chose on the full 768 dimensions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

GATE_THRESHOLDS = t.linspace(0, 0.6, 61)

GATE_MARGINS = t.linspace(0, 0.2, 41)

SHUFFLED_TOOL_ORDER = [1, 2, 3, 4, 5, 0]


def route_at_dim(dim: int) -> dict:
    """Gates chosen on dev at this dim, then the router and both controls on the test requests."""
    tools = embed(embedder, tool_documents, dim=dim, kind="document").cpu()
    shuffled_tools = embed(
        embedder,
        [f"{name}: {utils.TOOLS[utils.TOOL_NAMES[j]]}" for name, j in zip(utils.TOOL_NAMES, SHUFFLED_TOOL_ORDER)],
        dim=dim,
        kind="document",
    ).cpu()
    dev_similarity = cosine_similarity_matrix(embed(embedder, dev_texts, dim=dim, kind="query").cpu(), tools)
    test_queries = embed(embedder, test_texts, dim=dim, kind="query").cpu()
    test_similarity = cosine_similarity_matrix(test_queries, tools)
    threshold, margin = calibrate_gates(
        dev_similarity, dev_labels, no_call_id=NO_CALL_ID, thresholds=GATE_THRESHOLDS, margins=GATE_MARGINS
    )
    predictions = route_with_abstention(test_similarity, threshold=threshold, min_margin=margin, no_call_id=NO_CALL_ID)
    shuffled = route_with_abstention(
        cosine_similarity_matrix(test_queries, shuffled_tools), threshold=threshold, min_margin=margin, no_call_id=NO_CALL_ID
    )
    return {
        "dim": dim,
        "threshold": threshold,
        "margin": margin,
        "similarity": test_similarity,
        "predictions": predictions,
        "router": routing_report(predictions, test_labels, no_call_id=NO_CALL_ID),
        "shuffled": routing_report(shuffled, test_labels, no_call_id=NO_CALL_ID),
        "always_call": routing_report(test_similarity.argmax(dim=-1), test_labels, no_call_id=NO_CALL_ID),
    }


if MAIN:
    full = route_at_dim(768)
    print(f"gates chosen on dev: threshold {full['threshold']:.2f}, margin {full['margin']:.3f}")
    display(
        pd.DataFrame(
            [{"run": name, **full[key].__dict__} for name, key in
             [("router", "router"), ("shuffled descriptions", "shuffled"), ("always call", "always_call")]]
        ).round(3)
    )
    top2 = full["similarity"].topk(2, dim=-1).values
    wrong = (full["predictions"] != test_labels).nonzero().flatten().tolist()
    display(
        pd.DataFrame(
            {
                "request": [test_texts[i] for i in wrong],
                "right action": [LABEL_NAMES[test_labels[i]] for i in wrong],
                "router": [LABEL_NAMES[full["predictions"][i]] for i in wrong],
                "top score": [round(top2[i, 0].item(), 3) for i in wrong],
                "margin": [round((top2[i, 0] - top2[i, 1]).item(), 3) for i in wrong],
            }
        )
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

On dev, the gates come out at threshold 0.15 and margin 0.095. On the test requests the router gets 26 of the 30 tool
requests right (0.867) and abstains on all 10 no-call requests (1.00), so it never calls a tool it shouldn't.

Look at the four misses: every one is an **abstention**, not a wrong tool. "block two hours on Friday for the quarterly
review" has a top score of 0.167, and "let Alex know dinner is at eight" leads by only 0.030. The gates trade these
false abstentions for zero unwanted calls, because the dev objective weights the two kinds of error equally. If a
missed call cost you more than an unwanted one, you would weight the objective differently.

The controls behave as in the toy. Shuffled descriptions get 1 tool request in 30 right (0.033) but still abstain on
every no-call request, because abstention only looks at how high the scores are. Always-call gets every tool request
right and calls a tool on all 10 no-call requests.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result: routing against embedding size

Now shrink the embedding. At each size you choose new gates on the development requests and score the test requests,
with both controls on the same axes. The toy router's 1.00 is drawn as a reference line: what routing looks like when
the encoder is exact.

**Make a prediction first:** at 128 dimensions, a sixth of the full vector, how much tool accuracy and abstention
accuracy are left?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

MATRYOSHKA_DIMS = [768, 512, 256, 128]

if MAIN:
    by_dim = [full] + [route_at_dim(dim) for dim in MATRYOSHKA_DIMS[1:]]
    display(
        pd.DataFrame(
            [
                {
                    "dim": run["dim"],
                    "threshold": run["threshold"],
                    "margin": run["margin"],
                    "tool accuracy": run["router"].tool_accuracy,
                    "abstention accuracy": run["router"].abstention_accuracy,
                    "shuffled: tool accuracy": run["shuffled"].tool_accuracy,
                    "always call: abstention accuracy": run["always_call"].abstention_accuracy,
                }
                for run in by_dim
            ]
        ).round(3)
    )

    fig, (ax_tool, ax_abstain) = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, constrained_layout=True)
    x = list(range(len(MATRYOSHKA_DIMS)))
    for ax, key, title in [
        (ax_tool, "tool_accuracy", "Tool accuracy (30 test requests that need a tool)"),
        (ax_abstain, "abstention_accuracy", "Abstention accuracy (10 that need no call)"),
    ]:
        ax.plot(x, [getattr(run["router"], key) for run in by_dim], "o-", color="#2a6f97", lw=2, label="router")
        ax.plot(x, [getattr(run["shuffled"], key) for run in by_dim], "s--", color="#c44e52", label="shuffled descriptions")
        ax.plot(x, [getattr(run["always_call"], key) for run in by_dim], "^:", color="#d18f00", label="always call")
        ax.axhline(1.0, color="grey", lw=1, ls="-", alpha=0.5, label="toy router (exact encoder)")
        ax.set(title=title, ylim=(-0.05, 1.08), xlabel="embedding dimensions kept")
        ax.set_xticks(x, MATRYOSHKA_DIMS)
    ax_tool.legend(frameon=False, loc="center left")
    fig.suptitle("Routing on EmbeddingGemma as the embedding shrinks, gates chosen on dev at each size", fontweight="bold")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/embedding_router_by_dim.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Tool accuracy stays between 0.87 and 0.93 all the way down to 128 dimensions (one request is 0.033, so these
differences are one or two requests). Abstention holds at 1.00 down to 256 and drops to 0.80 at 128: two unrelated
requests now look close enough to a tool to get through. With fewer coordinates, unrelated texts end up more similar to
everything, and the confidence gate is the first thing to feel it.

The shuffled-description control stays at 0.033 at every size, and always-call's abstention stays at 0. Both controls
fail on the same axes at every size, so the router's numbers come from the descriptions and the gates, not from the
embedding size. Matryoshka training did what it promised: a sixth of the vector keeps nearly all the routing.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Add a seventh tool and some requests of your own, and see where the router calls and where it abstains. The cell
reuses the 768-dimensional gates you chose on dev. Before you run it, write down which of your requests you expect to
abstain.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    my_tools = {**utils.TOOLS, "order_taxi": "Book a taxi or ride to an address."}
    my_requests = [
        "get me a cab to the station",
        "I need a ride home",
        "what time is it in Lima",
        "remind me to buy milk",
    ]
    my_names = list(my_tools)
    my_tool_vectors = embed(embedder, [f"{n}: {d}" for n, d in my_tools.items()], dim=768, kind="document").cpu()
    my_similarity = cosine_similarity_matrix(embed(embedder, my_requests, dim=768, kind="query").cpu(), my_tool_vectors)
    my_predictions = route_with_abstention(
        my_similarity, threshold=full["threshold"], min_margin=full["margin"], no_call_id=len(my_names)
    )
    my_top2 = my_similarity.topk(2, dim=-1)
    display(
        pd.DataFrame(
            {
                "request": my_requests,
                "best tool": [my_names[i] for i in my_top2.indices[:, 0].tolist()],
                "top score": my_top2.values[:, 0].round(decimals=3).tolist(),
                "margin": (my_top2.values[:, 0] - my_top2.values[:, 1]).round(decimals=3).tolist(),
                "router": [(my_names + ["NO_CALL"])[i] for i in my_predictions.tolist()],
            }
        )
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** On a real encoder the router needs gates chosen on development data. The same controls still separate
the two claims: shuffled descriptions break tool choice, and always-call breaks abstention. A Matryoshka embedding
keeps most of its routing ability at a fraction of its size, and the abstention gate is the first thing to suffer.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Inside a function-calling model
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## FunctionGemma

A router only picks a tool. [FunctionGemma](https://huggingface.co/google/functiongemma-270m-it) is a 270M Gemma 3
model fine-tuned to read tool declarations and write the call itself, with arguments. Its chat template turns each
JSON declaration into text like

```text
<start_function_declaration>declaration:get_weather{description:<escape>Get the current weather ...<escape>,
parameters:{...}}<end_function_declaration>
```

and the model answers a request with

```text
<start_function_call>call:get_weather{city:<escape>Osaka<escape>}<end_function_call>
```

or with plain text when it decides not to call. To read its **choice** of tool, append `<start_function_call>call:` to
the prompt and ask how likely each tool's name is as the continuation. That is a forced choice: it tells you which tool
the model prefers *if* it calls one. Run the next cell to see a full prompt and one generated call.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    fg_tokenizer = AutoTokenizer.from_pretrained(FUNCTIONGEMMA[0], revision=FUNCTIONGEMMA[1])
    fg_model = AutoModelForCausalLM.from_pretrained(FUNCTIONGEMMA[0], revision=FUNCTIONGEMMA[1], dtype=t.float32)
    fg_model = fg_model.to(device).eval().requires_grad_(False)
    fg_tools = utils.tool_declarations()
    example_ids, example_names = utils.encode_tool_prompt(fg_tokenizer, "will I need an umbrella in Osaka tomorrow", fg_tools)
    print(fg_tokenizer.decode(example_ids)[-600:])
    with t.no_grad():
        generated = fg_model.generate(t.tensor([example_ids[:-2]], device=device), max_new_tokens=24, do_sample=False)
    print("\ngenerated:", fg_tokenizer.decode(generated[0, len(example_ids) - 2 :]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `tool_choice_logit`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 12 minutes on this exercise.
> ```

`prompt_ids` ends with `call:`, and `name_ids[i]` are the tokens of tool `i`'s name followed by `{` (the `{` stops a
name that is a prefix of another from winning). Return a tensor of shape `(n_tools,)`: for each tool, the sum of the
log-probabilities of its name tokens, each predicted from the position before it.

Names have different lengths. Score them all in one batch by padding the shorter ones at the end: with causal
attention, padding after a token can't change that token's logits.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def tool_choice_logit(model, prompt_ids: list[int], name_ids: list[list[int]]) -> t.Tensor:
    """Log-probability of each tool's name tokens after the prompt, shape (n_tools,)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model_device = next(model.parameters()).device
    longest = max(map(len, name_ids))
    batch = t.tensor([prompt_ids + ids + [0] * (longest - len(ids)) for ids in name_ids], device=model_device)
    with t.no_grad():
        # Keep only the last `longest + 1` positions: the ones that predict name tokens. Over a 262k-token vocabulary,
        # the full sequence's log-probs would take gigabytes.
        log_probs = model(batch, logits_to_keep=longest + 1).logits.float().log_softmax(dim=-1)
    scores = []
    for row, ids in enumerate(name_ids):
        positions = t.arange(len(ids), device=model_device)
        scores.append(log_probs[row, positions, t.tensor(ids, device=model_device)].sum())
    return t.stack(scores).cpu()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_tool_choice_logit(tool_choice_logit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The token at sequence position `p` is predicted by the logits at position `p - 1`. The first name token sits at
position `len(prompt_ids)`, so read the logits from `len(prompt_ids) - 1` onward. Gather with
`log_probs[row, positions, token_ids]`.

To save memory, pass `logits_to_keep=longest + 1` to the model: it then returns logits for the last `longest + 1`
positions only, which are exactly the ones you need (the first of them is `len(prompt_ids) - 1`).
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the forced choice on the 30 test requests that need a tool. The same requests as in Part 2, so you can compare it
with the embedding router's tool accuracy.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def choose_tools(requests: list[str], tools: list[dict]) -> list[int]:
    """FunctionGemma's forced choice (index into `tools`) for each request."""
    choices = []
    for request in requests:
        prompt_ids, name_ids = utils.encode_tool_prompt(fg_tokenizer, request, tools)
        choices.append(tool_choice_logit(fg_model, prompt_ids, name_ids).argmax().item())
    return choices


if MAIN:
    tool_requests = [(r, LABEL_NAMES.index(label)) for r, label in utils.TEST_REQUESTS if label != utils.NO_CALL]
    fg_choices = choose_tools([r for r, _ in tool_requests], fg_tools)
    fg_accuracy = sum(c == label for c, (_, label) in zip(fg_choices, tool_requests)) / len(tool_requests)
    print(f"FunctionGemma forced choice: {fg_accuracy:.3f} on {len(tool_requests)} requests "
          f"(embedding router at 768 dims: {full['router'].tool_accuracy:.3f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which schema tokens decide the choice?

The prompt holds six declarations, a few hundred tokens. Which of them does the model use to pick `get_weather`? A
cheap first answer is **gradient × input**. Take the score difference between the chosen tool and the runner-up,
$\Delta = \log p(\text{chosen}) - \log p(\text{runner-up})$. For each prompt token, multiply the gradient of $\Delta$
with respect to that token's input embedding by the embedding itself, and sum over the embedding dimensions. For a
model that is linear in its inputs, these numbers add up exactly to $\Delta$. A transformer isn't linear, so treat them
as a first-order guess, and check the guess by deleting the tokens it points at.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `schema_token_attribution`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Return one number per prompt token: gradient × input of $\Delta$, the log-probability of `continuation_a` minus that
of `continuation_b`.

Get the prompt's embeddings from `model.get_input_embeddings()`, detach them and set `requires_grad_(True)`. Run the
model on `inputs_embeds`, the prompt embeddings followed by each continuation's embeddings, once per continuation.
Backpropagate $\Delta$ and return `(grad * embeddings).sum(-1)` for the prompt positions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def schema_token_attribution(model, prompt_ids: list[int], continuation_a: list[int], continuation_b: list[int]) -> t.Tensor:
    """Gradient x input of log p(a) - log p(b) for every prompt token, shape (len(prompt_ids),)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    embedding = model.get_input_embeddings()
    model_device = embedding.weight.device
    prompt = embedding(t.tensor([prompt_ids], device=model_device)).detach().requires_grad_(True)
    start = len(prompt_ids) - 1
    difference = 0.0
    for sign, continuation in [(1.0, continuation_a), (-1.0, continuation_b)]:
        continuation_embeddings = embedding(t.tensor([continuation], device=model_device)).detach()
        log_probs = model(inputs_embeds=t.cat([prompt, continuation_embeddings], dim=1)).logits[0].float().log_softmax(-1)
        difference = difference + sign * sum(log_probs[start + j, token] for j, token in enumerate(continuation))
    difference.backward()
    return (prompt.grad * prompt).sum(dim=-1)[0].detach().float().cpu()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_schema_token_attribution(schema_token_attribution)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Both continuations share the same `prompt` leaf tensor, so one `backward()` on the difference collects both
gradients. The test uses a fake model that reads only token 2, so all of $\Delta$ should land on position 2.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Run it on every test request: attribute the chosen tool against the runner-up, and add up the attribution on each
declaration's **name** tokens and **description** tokens. Then check the attribution by ablation. Zero the input
embeddings of the 10 schema tokens with the largest attribution, and see how much $\Delta$ falls. Compare that with
zeroing 10 schema tokens picked at random.

**Make a prediction first:** does FunctionGemma's choice rest more on the chosen tool's name or on its description?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def score_difference(prompt_ids, continuation_a, continuation_b, zero_positions=()) -> float:
    """log p(a) - log p(b), with the input embeddings at `zero_positions` set to zero."""
    embedding = fg_model.get_input_embeddings()
    with t.no_grad():
        prompt = embedding(t.tensor([prompt_ids], device=device)).clone()
        prompt[0, list(zero_positions)] = 0.0
        total = 0.0
        for sign, continuation in [(1.0, continuation_a), (-1.0, continuation_b)]:
            cont = embedding(t.tensor([continuation], device=device))
            log_probs = fg_model(inputs_embeds=t.cat([prompt, cont], dim=1)).logits[0].float().log_softmax(-1)
            total += sign * sum(log_probs[len(prompt_ids) - 1 + j, c].item() for j, c in enumerate(continuation))
    return total


if MAIN:
    attribution_rows = []
    ablation_rows = []
    rng = random.Random(0)
    for request, label in tool_requests:
        prompt_ids, name_ids = utils.encode_tool_prompt(fg_tokenizer, request, fg_tools)
        order = tool_choice_logit(fg_model, prompt_ids, name_ids).argsort(descending=True).tolist()
        chosen, runner_up = order[0], order[1]
        attribution = schema_token_attribution(fg_model, prompt_ids, name_ids[chosen], name_ids[runner_up])
        spans = utils.schema_spans(fg_tokenizer, prompt_ids, fg_tools)
        for tool_index, span in enumerate(spans):
            role = "chosen" if tool_index == chosen else "runner-up" if tool_index == runner_up else "other"
            for part in ("name", "description"):
                attribution_rows.append({"request": request, "tool": role, "part": part,
                                         "attribution": attribution[span[part]].sum().item()})
        schema_positions = sorted(p for span in spans for part in ("name", "description") for p in span[part])
        top = sorted(schema_positions, key=lambda p: -attribution[p].item())[:10]
        random_positions = rng.sample(schema_positions, 10)
        base = score_difference(prompt_ids, name_ids[chosen], name_ids[runner_up])
        ablation_rows.append({
            "request": request,
            "delta": base,
            "top-10 ablated": score_difference(prompt_ids, name_ids[chosen], name_ids[runner_up], top),
            "random-10 ablated": score_difference(prompt_ids, name_ids[chosen], name_ids[runner_up], random_positions),
            "attribution sum": attribution.sum().item(),
        })
    attribution_table = pd.DataFrame(attribution_rows).groupby(["tool", "part"])["attribution"].mean().unstack()
    ablation_table = pd.DataFrame(ablation_rows)
    display(attribution_table.loc[["chosen", "runner-up", "other"]].round(3))
    display(ablation_table[["delta", "top-10 ablated", "random-10 ablated", "attribution sum"]].describe().loc[["mean", "50%"]].round(3))

    fig, (ax_attr, ax_ablate) = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    attribution_table.loc[["chosen", "runner-up", "other"]].plot.bar(ax=ax_attr, color=["#d18f00", "#2a6f97"], rot=0)
    ax_attr.axhline(0, color="grey", lw=1)
    ax_attr.set(title="Mean attribution per declaration, 30 requests", ylabel="gradient × input (nats)",
                xlabel="declaration")
    ax_ablate.scatter(ablation_table["delta"], ablation_table["top-10 ablated"], label="top-10 attributed tokens zeroed",
                      color="#c44e52")
    ax_ablate.scatter(ablation_table["delta"], ablation_table["random-10 ablated"], label="10 random schema tokens zeroed",
                      color="#9aa5b1")
    lim = [min(0, ablation_table[["top-10 ablated", "random-10 ablated"]].min().min()) - 0.5, ablation_table["delta"].max() + 0.5]
    ax_ablate.plot(lim, lim, color="grey", lw=1, ls=":", label="no change")
    ax_ablate.axhline(0, color="black", lw=0.8)
    ax_ablate.set(title="Ablation check", xlabel="Δ, chosen minus runner-up (nats)", ylabel="Δ after ablation (nats)")
    ax_ablate.legend(frameon=False)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/functiongemma_attribution.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The chosen tool's **name** tokens carry the most attribution on average (+6.6 nats), and the runner-up's name pushes
the other way (-5.6). Descriptions carry little: -1.6 for the chosen tool, +0.4 for the runner-up. The other four
declarations sum to about zero. So FunctionGemma picks `get_weather` mostly because the request fits the *name*
`get_weather`.

The ablation check agrees. Zeroing the 10 schema tokens with the highest attribution drops the chosen tool's lead from
10.4 nats on average to -3.8: the choice flips. Zeroing 10 random schema tokens leaves the lead positive, at 13.7.

Notice what the check also shows: the attributions don't add up to the lead. Their sum is -7.8 on average, against a
real lead of +10.4. Gradient × input is exact only for a linear model, and a transformer isn't one. It's useful here
for *ranking* tokens, which the ablation confirms, not for reading off how many nats each one is worth.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A direction for "this is a weather request"

Attribution tells you where the model reads. Steering tests whether a representation is *used*: if you push the
residual stream along a direction and the choice changes, that direction carries the choice.

The simplest direction is a **difference of means**. Run many requests that pick `get_weather` and many that pick
`play_music`, record the residual stream at the last prompt position (the token that predicts the tool's name), and
subtract the two means. [9.1] builds refusal directions the same way.

The requests here are templates with a filler: "what's the weather in {city}", "put on {music}". Six cities and six
music fillers fit the direction; the other six of each are held out. No filler appears on both sides.

Two checks keep you honest. A **random direction** of the same length, added at the same place, tells you what any push
that large does: if it also turns music requests into weather calls, the direction isn't special. And the **reverse
push**: if the direction really encodes weather against music, *subtracting* it from weather requests should turn them
into music calls.

You might also want the control "the same direction at a layer where it carries no information". Here that layer
doesn't exist in a useful form: at layer 0 the last position holds the same token, `:`, for every request, so the two
means are identical and the direction is exactly zero. The probe below shows this.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


@t.no_grad()
def last_position_states(requests: list[str]) -> t.Tensor:
    """Residual stream at the last prompt position for every layer, shape (n_requests, n_layers + 1, d_model)."""
    states = []
    for request in requests:
        prompt_ids, _ = utils.encode_tool_prompt(fg_tokenizer, request, fg_tools)
        hidden = fg_model(t.tensor([prompt_ids], device=device), output_hidden_states=True).hidden_states
        states.append(t.stack([h[0, -1] for h in hidden]).float().cpu())
    return t.stack(states)


if MAIN:
    steering_sets = utils.steering_requests()
    states = {name: last_position_states(requests) for name, requests in steering_sets.items()}
    print({name: tuple(s.shape) for name, s in states.items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `tool_steering_direction`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 3 minutes on this exercise.
> ```

Return `mean(acts_a) - mean(acts_b)` over the first axis. Don't normalize it: its length is the natural unit for how
hard to push.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def tool_steering_direction(acts_a: t.Tensor, acts_b: t.Tensor) -> t.Tensor:
    """Difference of means between two sets of activations, shape (d_model,)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return acts_a.mean(dim=0) - acts_b.mean(dim=0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_tool_steering_direction(tool_steering_direction)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`acts_a.mean(dim=0) - acts_b.mean(dim=0)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before steering, check where the direction carries information. At each layer, fit the direction on the fit requests
and classify the held-out requests by which side of the midpoint between the two means they fall on.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    probe_accuracy = []
    for layer in range(states["weather_fit"].shape[1]):
        direction = tool_steering_direction(states["weather_fit"][:, layer], states["music_fit"][:, layer])
        midpoint = (states["weather_fit"][:, layer].mean(0) + states["music_fit"][:, layer].mean(0)) / 2
        weather_right = ((states["weather_eval"][:, layer] - midpoint) @ direction > 0).float().mean()
        music_right = 1 - ((states["music_eval"][:, layer] - midpoint) @ direction > 0).float().mean()
        probe_accuracy.append(((weather_right + music_right) / 2).item())
    print("held-out probe accuracy by layer:", [round(a, 2) for a in probe_accuracy])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `add_direction_hook`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

Return a forward hook for a decoder layer that adds `direction` to the layer's output hidden states at every position
from `start` on, and leaves earlier positions alone. A hook receives `(module, inputs, output)`. Depending on the
`transformers` version, a decoder layer's output is a tensor or a tuple whose first element is the hidden states;
handle both, and return the output.

We steer from the last prompt position on: that position predicts the first name token, and the name tokens after it
see the push too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def add_direction_hook(direction: t.Tensor, start: int):
    """A forward hook that adds `direction` to hidden states at positions >= start."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = t.cat([hidden[:, :start], hidden[:, start:] + direction.to(hidden)], dim=1)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    return hook
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_add_direction_hook(add_direction_hook)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Build a new tensor rather than editing in place: `t.cat([hidden[:, :start], hidden[:, start:] + direction], dim=1)`.
If the output was a tuple, return `(new_hidden, *output[1:])`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Steer music requests toward weather

`hidden_states[L]` is the output of decoder layer `L - 1`, so a direction read at layer `L` is added by a hook on
`fg_model.model.layers[L - 1]`. We use layer 11, the later of the two layers where the probe reaches 1.00, and steer
the 24 held-out music requests (and, for the reverse push, the 24 held-out weather requests). `alpha` scales the
direction:
at `alpha = 1` you would add the whole difference between the two means; here we stay at half of that or less.

**Make a prediction first:** a random direction of the same length, at `alpha = 0.5`: does it leave the music requests
alone, turn them into weather calls, or do something else?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

STEER_LAYER = 11

STEER_ALPHAS = [0.125, 0.25, 0.5]


def steer_tool_choice(requests: list[str], vector: t.Tensor, layer: int) -> list[str]:
    """FunctionGemma's forced choice for each request with `vector` added at the output of hidden layer `layer`."""
    choices = []
    for request in requests:
        prompt_ids, name_ids = utils.encode_tool_prompt(fg_tokenizer, request, fg_tools)
        hook = add_direction_hook(vector.to(device), start=len(prompt_ids) - 1)
        handle = fg_model.model.layers[layer - 1].register_forward_hook(hook)
        try:
            choices.append(utils.TOOL_NAMES[tool_choice_logit(fg_model, prompt_ids, name_ids).argmax().item()])
        finally:
            handle.remove()
    return choices


def flip_rate(vector: t.Tensor, layer: int, requests: list[str], target: str = "get_weather") -> float:
    """The share of `requests` whose steered choice is `target`."""
    return sum(choice == target for choice in steer_tool_choice(requests, vector, layer)) / len(requests)


if MAIN:
    weather_direction = tool_steering_direction(
        states["weather_fit"][:, STEER_LAYER], states["music_fit"][:, STEER_LAYER]
    )
    generator = t.Generator().manual_seed(0)
    random_direction = t.randn(weather_direction.shape, generator=generator)
    random_direction = random_direction / random_direction.norm() * weather_direction.norm()
    music_eval, weather_eval = steering_sets["music_eval"], steering_sets["weather_eval"]
    print(f"direction length {weather_direction.norm():.0f}; residual stream length at layer {STEER_LAYER}: "
          f"{states['music_eval'][:, STEER_LAYER].norm(dim=-1).mean():.0f}")
    print("unsteered:", {name: pd.Series(steer_tool_choice(reqs, t.zeros_like(weather_direction), STEER_LAYER)).value_counts().to_dict()
                         for name, reqs in [("music", music_eval), ("weather", weather_eval)]})
    steering_rows = []
    for alpha in STEER_ALPHAS:
        for label, vector, requests in [
            ("+ direction, music requests", weather_direction, music_eval),
            ("+ random, music requests", random_direction, music_eval),
            ("- direction, weather requests", -weather_direction, weather_eval),
            ("- random, weather requests", -random_direction, weather_eval),
        ]:
            counts = pd.Series(steer_tool_choice(requests, alpha * vector, STEER_LAYER)).value_counts()
            steering_rows.append({"alpha": alpha, "condition": label, **(counts / len(requests)).to_dict()})
    steering_table = pd.DataFrame(steering_rows).fillna(0.0).set_index(["alpha", "condition"])
    display(steering_table.round(3))
    FLIP_MAIN = steering_table.loc[(0.5, "+ direction, music requests"), "get_weather"]

    fig, (ax_probe, ax_steer) = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    ax_probe.plot(range(len(probe_accuracy)), probe_accuracy, "o-", color="#2a6f97", label="held-out probe accuracy")
    ax_probe.axhline(0.5, color="grey", ls=":", label="chance")
    ax_probe.axvline(STEER_LAYER, color="#d18f00", lw=1, label=f"steering layer {STEER_LAYER}")
    ax_probe.set(title="Where the weather-vs-music direction carries information", xlabel="layer (hidden_states index)",
                 ylabel="accuracy", ylim=(0.4, 1.05))
    ax_probe.legend(frameon=False, loc="lower right")
    for label, target, style in [
        ("+ direction, music requests", "get_weather", "o-"),
        ("+ random, music requests", "get_weather", "s--"),
        ("- direction, weather requests", "play_music", "^-"),
        ("- random, weather requests", "play_music", "v--"),
    ]:
        values = [steering_table.loc[(alpha, label)].get(target, 0.0) for alpha in STEER_ALPHAS]
        ax_steer.plot(STEER_ALPHAS, values, style, label=f"{label} -> {target}")
    ax_steer.set(title=f"Steering at layer {STEER_LAYER}, 24 held-out requests each",
                 xlabel="alpha (multiples of the mean difference)", ylabel="share switched to the other tool",
                 ylim=(-0.05, 1.05))
    ax_steer.set_xticks(STEER_ALPHAS)
    ax_steer.legend(frameon=False, fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/functiongemma_steering.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The probe is at chance (0.50) at layer 0, where every request's last position holds the same token, and reaches 1.00
at layers 10 and 11. The direction at layer 11 is 1,278 long, about an eighth of the residual stream there (9,479).

Without steering, 20 of the 24 music requests pick `play_music` (3 pick `set_timer`, 1 `get_weather`). Adding the
weather direction moves them steadily toward `get_weather`: 1 of 24 at `alpha = 0.125`, 5 at 0.25, 13 at 0.5.
Subtracting it moves weather requests toward `play_music`: 6 of 24 at 0.5. The push works in both directions, which is
what you'd expect if the direction encodes weather against music rather than just "something unusual".

The random direction of the same length is the important control. At `alpha = 0.5` it changes **every** music request,
but to `set_timer`, never to `get_weather`. So a push this large does break the choice, and only the
difference-of-means direction breaks it toward weather. If you had measured only "did the choice change?", the random
direction would have looked like a better steering vector than the real one.
</details>

**Summary.** FunctionGemma's forced choice is right on 23 of 30 requests, below the embedding router's 26.
Gradient × input says it decides mostly from tool names, and ablating the top tokens confirms that ranking. A
difference of means at layer 11 steers the choice both ways. A random direction of the same length also changes the
choice, but to a different tool, so always check *where* a steered choice goes, not only whether it moved.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Evaluating a specialist model
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the medical fine-tune know more medicine?

[MedGemma 4B](https://huggingface.co/google/medgemma-4b-it) is Gemma 3 4B trained further on medical text and images.
Google reports that it beats its base model on medical exam questions. Suppose your team has to decide whether to use
it, and asks you to check that claim. This part is about designing that check. It is an evaluation lesson, not a
medical one: the models never write medical text, and we only read which answer **letter** each model prefers.

The questions come from [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) (Apache 2.0), a set of
Indian medical entrance exam questions with four options each. We take 600 single-answer questions from its
validation split, skipping the ones that refer to a picture. Each model gets the same chat prompt:

```text
Answer the multiple-choice question with the letter of the correct option only.

Question: Christmas disease is due to deficiency of
A. ...
B. ...
```

and we read the next-token logits of `A`, `B`, `C` and `D`.

Both models are gated, about 8.6 GB each in bfloat16, and need a CUDA GPU with about 10 GB free. They are loaded one at
a time.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write the claims and their controls first

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Before you run anything, write down three claims this evaluation could support, and for each the control that would
catch it being wrong. One claim per line, in the cell below. Then open the dropdown.

Some prompts: a gap of 3 points on 600 questions could be luck. A model might prefer the letter `A`, and the answers
might be unevenly spread over the letters. And a model fine-tuned on medical exams may have seen these very questions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_claims = """
1.
2.
3.
"""

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - the three claims we test</summary>

1. **MedGemma answers more of these questions correctly than Gemma 3 4B.** Control: a paired bootstrap interval for
   the difference. Both models answer the *same* questions, so resample questions, not models.
2. **The gap is knowledge, not a preference for an answer position.** Control: shuffle the order of the options, three
   times with different seeds, and check the gap doesn't move. Also compare each model's letter choices with the true
   letter distribution.
3. **The gap is not memorized test questions.** Control: a contamination probe. A model that has memorized a question
   finds its exact wording much more likely than a paraphrase. Compare that gap between the two models: the base model
   is the reference for how much more likely exam wording is anyway.

A fourth check is cheap and catches a silent failure: the **format**. If a model's most likely next token isn't a
letter at all, reading the letter logits measures something the model wasn't trying to say.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `shuffle_options`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return a new list of items with each item's four options in a random order (one `random.Random(seed)` for the whole
list), and `answer` moved to wherever the correct option ended up. Items are frozen dataclasses: use
`dataclasses.replace`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shuffle_options(items: list[utils.McqItem], seed: int) -> list[utils.McqItem]:
    """The same questions with their options in a seeded random order, and `answer` remapped."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rng = random.Random(seed)
    shuffled = []
    for item in items:
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        shuffled.append(replace(item, options=tuple(item.options[j] for j in order), answer=order.index(item.answer)))
    return shuffled
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_shuffle_options(shuffle_options)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`order` lists, for each new position, which old option goes there. The correct option was at `item.answer`, so it is
now at `order.index(item.answer)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `letter_predictions`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

`last_logits` has shape `(n_items, vocab)`: the logits for the token after the prompt. Return two tensors: the index
(0 to 3) of the highest-scoring letter among `letter_ids`, and whether the top token over the **whole** vocabulary is
one of the letters (the format check).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def letter_predictions(last_logits: t.Tensor, letter_ids: list[int]) -> tuple[t.Tensor, t.Tensor]:
    """The best of the four letters per item, and whether a letter is the overall top token."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    letters = t.tensor(letter_ids, device=last_logits.device)
    return last_logits[:, letters].argmax(dim=-1), t.isin(last_logits.argmax(dim=-1), letters)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_letter_predictions(letter_predictions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Index the logits with the letter ids, `last_logits[:, letters]`, then `argmax`. For the format check, `t.isin` tests
membership element-wise.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `paired_bootstrap_difference`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

`a` and `b` are boolean tensors: whether model A and model B got each question right. Return the observed mean of
`a - b` and a 95% interval for it: resample the questions with replacement `n_resamples` times, take the mean
difference of each resample, and report the 2.5% and 97.5% quantiles.

The word that matters is **paired**. Draw one set of question indices per resample and use it for both models.
Questions differ far more in difficulty than the two models differ from each other, and pairing cancels that out. If
you resampled `a` and `b` separately, the interval would include all of that difficulty noise and come out several
times too wide.

<details><summary>Go deeper</summary>

[0.7 Foundations Toolkit, Part
5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds
the bootstrap step by step.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def paired_bootstrap_difference(
    a: t.Tensor, b: t.Tensor, n_resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Observed mean of a - b and its 95% paired bootstrap interval."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = a.float().cpu() - b.float().cpu()
    generator = t.Generator().manual_seed(seed)
    indices = t.randint(0, len(difference), (n_resamples, len(difference)), generator=generator)
    means = difference[indices].mean(dim=1)
    return difference.mean().item(), means.quantile(0.025).item(), means.quantile(0.975).item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_paired_bootstrap_difference(paired_bootstrap_difference)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.randint(0, n, (n_resamples, n), generator=g)` gives every resample's indices at once. `difference[indices]` then
has shape `(n_resamples, n)`; average over the last axis and take `quantile`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sequence_nll`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

The contamination probe needs the mean per-token negative log-likelihood of a text. Given `logits` of shape
`(1, seq, vocab)` from a forward pass on `ids` of shape `(1, seq)`, return the mean cross-entropy of each token given
the ones before it.

<details><summary>Go deeper</summary>

[0.7 Foundations Toolkit, Part
1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) derives
cross-entropy as a negative log-likelihood.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def sequence_nll(logits: t.Tensor, ids: t.Tensor) -> t.Tensor:
    """Mean negative log-likelihood per predicted token, as a 0-d tensor."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return t.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, 1:])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sequence_nll(sequence_nll)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The logits at position `t` predict the token at position `t + 1`. So score `ids[0, 1:]` against `logits[0, :-1]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Run the evaluation

For each model in turn: the 600 questions in their original order and in three shuffled orders, and the mean NLL of 20
questions verbatim and of a paraphrase of each, written for this lesson. Then the model is deleted before the next one
loads.

**Make a prediction first:** when the options are shuffled, does MedGemma's lead over its base model grow, shrink or
stay about the same?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


@t.inference_mode()
def question_nll(model, tokenizer, texts: list[str]) -> t.Tensor:
    """Mean per-token NLL of each text on its own, with a beginning-of-sequence token."""
    out = []
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        out.append(sequence_nll(model(input_ids=ids).logits, ids).item())
    return t.tensor(out)


def evaluate_specialists(
    orderings: dict[str, list[utils.McqItem]], verbatim: list[str] = (), paraphrased: list[str] = ()
) -> dict:
    """Both models' letter choices on every ordering, and the NLL of each verbatim and paraphrased question."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    results = {}
    for name, (repo, revision) in [("MedGemma 4B", MEDGEMMA), ("Gemma 3 4B", GEMMA3)]:
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        model = AutoModelForImageTextToText.from_pretrained(repo, revision=revision, dtype=t.bfloat16).to(device).eval()
        letter_ids = [tokenizer.encode(letter, add_special_tokens=False)[0] for letter in utils.LETTERS]
        runs = {}
        for label, ordered in orderings.items():
            predicted, follows = letter_predictions(utils.mcq_last_logits(model, tokenizer, ordered), letter_ids)
            answers = t.tensor([item.answer for item in ordered])
            runs[label] = {"correct": predicted.eq(answers), "predicted": predicted, "follows_format": follows}
        results[name] = {
            "runs": runs,
            "nll_verbatim": question_nll(model, tokenizer, verbatim),
            "nll_paraphrase": question_nll(model, tokenizer, paraphrased),
        }
        del model
        gc.collect()
        t.cuda.empty_cache()
    return results


if MAIN:
    if RUN_SPECIALIST:
        mcq_items = utils.load_medmcqa_items(600)
        orderings = {"original": mcq_items, **{f"shuffled, seed {s}": shuffle_options(mcq_items, s) for s in (1, 2, 3)}}
        verbatim, paraphrased = utils.paraphrase_pairs()
        # Park the two small models on the CPU so the 4B models have the GPU to themselves.
        embedder.to("cpu"), fg_model.to("cpu")
        t.cuda.empty_cache()
        specialists = evaluate_specialists(orderings, verbatim, paraphrased)
        embedder.to(device), fg_model.to(device)
        rows = []
        for label in orderings:
            med = specialists["MedGemma 4B"]["runs"][label]
            base = specialists["Gemma 3 4B"]["runs"][label]
            diff, low, high = paired_bootstrap_difference(med["correct"], base["correct"])
            rows.append(
                {
                    "order": label,
                    "MedGemma 4B": med["correct"].float().mean().item(),
                    "Gemma 3 4B": base["correct"].float().mean().item(),
                    "difference": diff,
                    "95% interval": f"[{low:+.3f}, {high:+.3f}]",
                    "format followed (Med, base)": (
                        f"{med['follows_format'].float().mean():.3f}, {base['follows_format'].float().mean():.3f}"
                    ),
                }
            )
        specialist_table = pd.DataFrame(rows)
        display(specialist_table.round(3))
        true_letters = t.bincount(t.tensor([item.answer for item in mcq_items]), minlength=4)
        display(
            pd.DataFrame(
                {
                    "true answers": true_letters.tolist(),
                    **{
                        name: t.bincount(specialists[name]["runs"]["original"]["predicted"], minlength=4).tolist()
                        for name in specialists
                    },
                },
                index=list(utils.LETTERS),
            ).T
        )
        contamination = {
            name: (result["nll_paraphrase"] - result["nll_verbatim"]) for name, result in specialists.items()
        }
        display(
            pd.DataFrame(
                [
                    {
                        "model": name,
                        "NLL verbatim": result["nll_verbatim"].mean().item(),
                        "NLL paraphrase": result["nll_paraphrase"].mean().item(),
                        "paraphrase - verbatim": contamination[name].mean().item(),
                    }
                    for name, result in specialists.items()
                ]
            ).round(3)
        )
        gap_difference = paired_bootstrap_difference(
            contamination["MedGemma 4B"], contamination["Gemma 3 4B"], n_resamples=10_000
        )
        print(
            "MedGemma's verbatim-over-paraphrase advantage minus the base model's: "
            f"{gap_difference[0]:+.3f} nats per token, 95% interval [{gap_difference[1]:+.3f}, {gap_difference[2]:+.3f}]"
        )

        fig, (ax_acc, ax_diff, ax_nll) = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
        labels = list(orderings)
        x = t.arange(len(labels)).numpy()
        ax_acc.bar(x - 0.2, specialist_table["MedGemma 4B"], 0.4, label="MedGemma 4B", color="#2a6f97")
        ax_acc.bar(x + 0.2, specialist_table["Gemma 3 4B"], 0.4, label="Gemma 3 4B", color="#9aa5b1")
        ax_acc.axhline(0.25, color="grey", ls=":", label="chance (4 options)")
        ax_acc.set_xticks(x, [label.replace(", ", "\n") for label in labels])
        ax_acc.set(title="Accuracy on 600 MedMCQA questions", ylabel="accuracy", ylim=(0, 1))
        ax_acc.legend(frameon=False)
        intervals = [paired_bootstrap_difference(
            specialists["MedGemma 4B"]["runs"][label]["correct"], specialists["Gemma 3 4B"]["runs"][label]["correct"]
        ) for label in labels]
        ax_diff.errorbar(
            x, [d for d, _, _ in intervals],
            yerr=[[d - lo for d, lo, _ in intervals], [hi - d for d, _, hi in intervals]],
            fmt="o", color="#2a6f97", capsize=4, label="MedGemma - Gemma 3, 95% paired interval",
        )
        ax_diff.axhline(0, color="grey", lw=1)
        ax_diff.set_xticks(x, [label.replace(", ", "\n") for label in labels])
        ax_diff.set(title="The specialist's lead, by option order", ylabel="accuracy difference")
        ax_diff.legend(frameon=False, loc="lower right")
        for i, (name, gap) in enumerate(contamination.items()):
            ax_nll.scatter(t.full_like(gap, i) + t.linspace(-0.12, 0.12, len(gap)), gap, alpha=0.6, s=18)
            ax_nll.plot([i - 0.2, i + 0.2], [gap.mean(), gap.mean()], color="black", lw=2)
        ax_nll.axhline(0, color="grey", lw=1)
        ax_nll.set_xticks(range(len(contamination)), list(contamination))
        ax_nll.set(title="Contamination probe: 20 questions", ylabel="NLL(paraphrase) - NLL(verbatim), nats/token")
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/specialist_evaluation.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**Claim 1, MedGemma knows more.** In the original order MedGemma gets 52.2% and Gemma 3 4B 40.5%, a difference of
+11.7 points with a paired 95% interval of [+7.5, +15.8]. The interval is well clear of zero.

**Claim 2, not an answer-order artefact.** The answers in this sample aren't spread evenly: A is right 226 times out
of 600, D only 99. Both models also pick A most often and D least, so part of each model's score in the original order
comes from that match. Shuffling the options removes it. Both models lose a little (MedGemma 49–50%, Gemma 3 4B
39–42%), and the lead shrinks to +7.5 to +10.2 points over three shuffles. Every interval stays above zero. So a few
points of the original lead came from position, and most of it survives.

**Claim 3, not memorized questions.** Both models find the paraphrases *more* likely than the original questions,
because the originals are terse exam English. So the raw gap means nothing by itself. The base model is the
reference. If MedGemma had memorized these questions, its verbatim advantage would be larger than the base model's. It
is slightly smaller instead (-0.10 nats per token, interval [-0.56, +0.36]), so there is no sign of memorization. With
only 20 paraphrases that is weak evidence, not proof of a clean test set.

**Format.** Both models put a letter first on at least 99.7% of the questions, so reading the letter logits measures
what they were trying to say.
</details>

**Summary.** Write the claims and their controls before you look at the numbers. Here MedGemma's lead over its
base model is real (the paired interval excludes zero), mostly not an answer-order effect (it survives shuffling,
shrinking from 11.7 to 7.5–10.2 points), and shows no sign of memorization on a small probe. None of that says the
model gives safe medical advice: the evaluation scored letters on exam questions, and that is all it supports.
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
You've built a router that can abstain, looked inside a function-calling model, and run a controlled comparison of a
specialist with its base model. We ran five more experiments, each changing one thing, and we haven't shown you any
of them. Before you see them, predict them.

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

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one. The score
is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

Question 5 uses the two 4B models, so it needs the GPU run; on a CPU, answer it anyway and skip its reveal.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. The toy router without a margin gate &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** Your toy router used `threshold=0.60` and `min_margin=0.15`, and abstained on all four no-call
requests.

**This question changes.** You drop the margin gate.

```diff
- route_with_abstention(toy_similarity, threshold=0.60, min_margin=0.15, no_call_id=TOY_NO_CALL)
+ route_with_abstention(toy_similarity, threshold=0.60, min_margin=0.0, no_call_id=TOY_NO_CALL)
```

The hallucination rate on the four no-call requests is:

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 0.25 | 0.5 | 0.75 | 1 |

## Q2. A 64-dimensional embedding &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** You routed the test requests at 768, 512, 256 and 128 dimensions, choosing new gates on dev at
each size. EmbeddingGemma was trained to make 128 dimensions usable, but not fewer.

**This question changes.** You keep only the first 64.

```diff
- route_at_dim(128)
+ route_at_dim(64)
```

Tool accuracy on the 30 test requests that need a tool is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.7 | 0.7 to 0.83 | 0.83 to 0.95 | 0.95 or more |

## Q3. Steering twice as hard &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At `alpha = 0.5`, the weather direction at layer 11 turned 13 of the 24 held-out
music requests into weather calls, and `alpha = 0.25` turned 5.

**This question changes.** You double the strength again, to the full difference of means.

```diff
- steer_tool_choice(music_eval, 0.5 * weather_direction, STEER_LAYER)
+ steer_tool_choice(music_eval, 1.0 * weather_direction, STEER_LAYER)
```

The fraction of music requests that now call `get_weather` is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.6 | 0.6 to 0.8 | 0.8 or more |

## Q4. Tools without names &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** With the real tool names, FunctionGemma's forced choice was right on 23 of the 30 test
requests.

**This question changes.** You rename the tools `tool_1` to `tool_6`, in the same order, and keep every description.

```diff
- fg_tools = utils.tool_declarations()
+ fg_tools = utils.tool_declarations(names=[f"tool_{i}" for i in range(1, 7)])
```

Forced-choice accuracy on the same 30 requests is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.6 | 0.6 to 0.8 | 0.8 or more |

## Q5. The right answer is always D &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Shuffling the options moved MedGemma's lead over Gemma 3 4B from 11.7 points to between 7.5 and 10.2,
and you saw how often each model picks each letter.

**This question changes.** For each of the 600 questions you move the correct option to position D, keeping the
other three in their order.

```diff
- orderings = {"original": mcq_items, ...}
+ orderings = {"answer at D": [answer_at_d(item) for item in mcq_items]}
```

MedGemma's accuracy minus Gemma 3 4B's, in percentage points, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below -5 | -5 to 5 | 5 to 10 | 10 to 20 | 20 or more |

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
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("d", points=3),
        "Q3": Interval("e", points=3),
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
<summary>Reveal - Q1: the toy router without a margin gate</summary>

**Answer: c (0.50).** The two unrelated requests still abstain: their top score is 0.00, below the 0.60 threshold.
The two ties, `weather or music` and `calendar or playlist`, score 0.71, which clears the threshold. With the margin
gate gone, the router calls one of the two tools, so 2 of the 4 no-call rows hallucinate. The two gates catch
different failures, and the threshold alone can't see a tie.
</details>

<details>
<summary>Reveal - Q2: a 64-dimensional embedding</summary>

**Answer: d (0.900).** At 64 dimensions, re-calibrated gates (threshold 0.21, margin 0.045) still get 27 of the 30
tool requests right, and abstention falls to 0.90. That is no worse than 128 dimensions on tool accuracy. Matryoshka
training covered 128 and up, but the leading coordinates still carry most of the tool identity below that. It isn't a
cliff here: the collapse comes further down (0.47 at 32 dimensions in our runs).
</details>

<details>
<summary>Reveal - Q3: steering twice as hard</summary>

**Answer: e (1.00).** At `alpha = 1` all 24 music requests switch to `get_weather`. The reverse push, subtracting the
direction from the weather requests, switches all 24 of them to `play_music`. The random direction of the same length
sends all 24 music requests to `set_timer`. The curve went 0.04, 0.21, 0.54 as alpha doubled, and doubling again
saturates it. A push of an eighth of the residual stream's length, along the right direction, is enough to take over
the choice completely.
</details>

<details>
<summary>Reveal - Q4: tools without names</summary>

**Answer: b (0.300).** With names `tool_1` to `tool_6`, forced-choice accuracy falls from 23 of 30 to 9 of 30. The
model picks `tool_1` or `tool_6` for almost every request: 22 of the 30 choices are one of those two. With the names
gone, it falls back on position in the list rather than reading the descriptions. That fits the attribution result:
the descriptions carried little of the choice even when the names were there.
</details>

<details>
<summary>Reveal - Q5: the right answer is always D</summary>

**Answer: d (+14.7 points).** With the right answer always at D, MedGemma gets 36.7% and Gemma 3 4B 22.0%, so
both lose a lot against the original order. Both models rarely pick D: 82 and 64 times out of 600 in the original
order. But Gemma 3 4B's dislike of D is stronger, so it loses more (it falls below the 25% chance level) and the gap
*grows*. Putting the answer at D measures knowledge plus position preference, and the two models' preferences differ.
That's why a single fixed order can make the gap look larger or smaller than it is, and why the lesson shuffles.
</details>

## What this quiz tested

- **Q1** checks that you can separate the two gates: a tie passes the threshold and only the margin stops it.
- **Q2** asks whether Matryoshka truncation degrades gracefully past the sizes it was trained for.
- **Q3** asks whether steering saturates, and where.
- **Q4** asks what a function-calling model reads: the name or the description.
- **Q5** asks you to combine two things you measured, each model's letter preferences and its knowledge, into one
  number.

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def answer_at_d(item: utils.McqItem) -> utils.McqItem:
    others = [option for k, option in enumerate(item.options) if k != item.answer]
    return replace(item, options=(*others, item.options[item.answer]), answer=3)


EDGES_Q1 = [0.125, 0.375, 0.625, 0.875]

EDGES_Q2 = [0.5, 0.7, 0.83, 0.95]

EDGES_Q3 = [0.2, 0.4, 0.6, 0.8]

EDGES_Q4 = [0.2, 0.4, 0.6, 0.8]

EDGES_Q5 = [-5, 5, 10, 20]

if MAIN:
    q1_predictions = route_with_abstention(toy_similarity, threshold=0.60, min_margin=0.0, no_call_id=TOY_NO_CALL)
    q1 = routing_report(q1_predictions, toy_labels, no_call_id=TOY_NO_CALL).hallucination_rate
    q2_run = route_at_dim(64)
    q2 = q2_run["router"].tool_accuracy
    q3 = flip_rate(1.0 * weather_direction, STEER_LAYER, music_eval)
    q3_random = pd.Series(steer_tool_choice(music_eval, 1.0 * random_direction, STEER_LAYER)).value_counts().to_dict()
    q3_reverse = flip_rate(-1.0 * weather_direction, STEER_LAYER, weather_eval, target="play_music")
    renamed = utils.tool_declarations(names=[f"tool_{i}" for i in range(1, 7)])
    q4_choices = choose_tools([r for r, _ in tool_requests], renamed)
    q4 = sum(c == label for c, (_, label) in zip(q4_choices, tool_requests)) / len(tool_requests)
    print(f"Q1: hallucination rate with min_margin=0: {q1:.2f}")
    print(f"Q2: 64 dims: tool accuracy {q2:.3f}, abstention accuracy {q2_run['router'].abstention_accuracy:.3f} "
          f"(gates {q2_run['threshold']:.2f}, {q2_run['margin']:.3f})")
    print(f"Q3: alpha 1: music -> weather {q3:.3f}; reverse push, weather -> music {q3_reverse:.3f}; "
          f"random direction sends the music requests to {q3_random}")
    print(f"Q4: renamed tools: {q4:.3f}; choices {[c + 1 for c in q4_choices]}")
    assert letter(q1, EDGES_Q1) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
    assert letter(q3, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
    assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
    bars = {"Q1\nno margin gate\n(hallucination)": q1, "Q2\n64 dims\n(tool accuracy)": q2,
            "Q3\nalpha 1\n(music to weather)": q3, "Q4\nrenamed tools\n(accuracy)": q4}
    if RUN_SPECIALIST:
        embedder.to("cpu"), fg_model.to("cpu")
        t.cuda.empty_cache()
        q5_runs = evaluate_specialists({"answer at D": [answer_at_d(item) for item in mcq_items]})
        q5_correct = {name: result["runs"]["answer at D"]["correct"] for name, result in q5_runs.items()}
        q5 = 100 * paired_bootstrap_difference(q5_correct["MedGemma 4B"], q5_correct["Gemma 3 4B"])[0]
        print(f"Q5: answer always at D: MedGemma {q5_correct['MedGemma 4B'].float().mean():.3f}, "
              f"Gemma 3 4B {q5_correct['Gemma 3 4B'].float().mean():.3f}, difference {q5:+.1f} points")
        assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
    print("The written key matches these runs.")

    fig, (ax_rates, ax_q5) = plt.subplots(1, 2, figsize=(13, 4.5), width_ratios=[2, 1], constrained_layout=True)
    ax_rates.bar(list(bars), list(bars.values()), color="#2a6f97")
    ax_rates.set(title="Quiz runs Q1 to Q4", ylabel="rate", ylim=(0, 1.05))
    if RUN_SPECIALIST:
        ax_q5.bar(list(q5_correct), [c.float().mean().item() for c in q5_correct.values()], color=["#2a6f97", "#9aa5b1"])
        ax_q5.axhline(0.25, color="grey", ls=":", label="chance")
        ax_q5.legend(frameon=False)
    ax_q5.set(title="Q5: correct answer always at D", ylabel="accuracy", ylim=(0, 1))
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/specialist_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

The left panel puts Q1 to Q4 on one axis: the hallucination rate without the margin gate (0.50), tool accuracy at 64
dimensions (0.90), the share of music requests that switch to weather at `alpha = 1` (1.00), and accuracy with
renamed tools (0.30). The right panel is Q5: both models' accuracy when the right answer is always at D, with chance
(0.25) dotted. Gemma 3 4B falls below chance.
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
## Name or description?

Q4 removed the names. Here is a sharper test: keep all six names and all six descriptions, but give each name another
tool's description. `get_weather` now says it plays music, and so on. For each request, does FunctionGemma pick the
declaration whose **name** fits it, or the one whose **description** fits it?

Predict first, then run it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fg_model.to(device)
    swap = [2, 3, 4, 5, 0, 1]
    swapped_tools = utils.tool_declarations(descriptions=[utils.TOOLS[utils.TOOL_NAMES[j]] for j in swap])
    swapped_choices = choose_tools([r for r, _ in tool_requests], swapped_tools)
    follows_name = sum(c == label for c, (_, label) in zip(swapped_choices, tool_requests)) / len(tool_requests)
    follows_description = sum(swap[c] == label for c, (_, label) in zip(swapped_choices, tool_requests)) / len(tool_requests)
    print(f"names and descriptions disagree: follows the name {follows_name:.3f}, "
          f"follows the description {follows_description:.3f}, neither {1 - follows_name - follows_description:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

When the names and descriptions disagree, FunctionGemma follows the **name** on 17 of 30 requests (0.567) and the
description on only 3 (0.100). On the other 10 it picks a declaration that matches neither. So in this model the
name decides, which matches the attribution result and Q4. In practice a vague or misleading tool name will hurt you
more than a vague description.
</details>

## What this lesson doesn't show

- **Written requests, not real traffic.** The 60 routing requests and the steering templates were written for this
  lesson. Real requests are longer, messier and come in very different proportions: if 1% of traffic needs no call,
  the right gates are different. Choose gates on a sample of your own traffic, with costs for each kind of error.
- **Forced choice is not the whole behaviour.** Part 3 asks which tool FunctionGemma would call *if* it called one. It
  doesn't measure whether it should have called at all, or whether its arguments are right. You saw it call
  `get_weather` for "what is the capital of Australia".
- **One direction, one pair of tools.** A difference of means for weather against music says little about the other
  15 pairs, or about requests that mention both.
- **Gradient × input is a first-order estimate.** The ablation check is what makes it believable here, and it is
  checked only on its top 10 tokens.
- **One specialist, multiple choice only.** A higher score on exam questions is not evidence that a model gives safe
  advice. Nothing here generated free text, and a deployment decision needs evaluation of exactly that, by clinicians.
- **20 paraphrases.** The contamination probe is a small sample with paraphrases written by one author. A larger,
  independent set would be needed before concluding that a model hasn't seen a benchmark.

## Further reading

- [EmbeddingGemma model card](https://huggingface.co/google/embeddinggemma-300m) and
  [Matryoshka representation learning](https://arxiv.org/abs/2205.13147) (Kusupati et al., 2022).
- [FunctionGemma model card](https://huggingface.co/google/functiongemma-270m-it).
- [Steering Llama 2 via contrastive activation addition](https://arxiv.org/abs/2312.06681) (Rimsky et al., 2023), the
  difference-of-means steering used here.
- [MedGemma technical report](https://arxiv.org/abs/2507.05201) and the
  [MedMCQA paper](https://arxiv.org/abs/2203.14371) (Pal et al., 2022).
- [Proving test set contamination in black-box language models](https://arxiv.org/abs/2310.17623) (Oren et al.,
  2023), a stronger contamination test than the paraphrase probe.
'''
