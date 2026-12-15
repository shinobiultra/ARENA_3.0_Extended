# %%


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

# %%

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

# %%

def mean_pool_embeddings(token_embeddings: t.Tensor, attention_mask: t.Tensor) -> t.Tensor:
    """Mean of the token vectors at unmasked positions, shape (batch, dim)."""
    mask = attention_mask.to(device=token_embeddings.device, dtype=token_embeddings.dtype)
    summed = (token_embeddings * mask.unsqueeze(-1)).sum(dim=1)
    return summed / mask.sum(dim=-1, keepdim=True).clamp_min(1)


if MAIN:
    tests.test_mean_pool_embeddings(mean_pool_embeddings)

# %%

def cosine_similarity_matrix(query_embeddings: t.Tensor, candidate_embeddings: t.Tensor) -> t.Tensor:
    """Cosine similarity of every query with every candidate, shape (n_queries, n_candidates)."""
    queries = query_embeddings / query_embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    candidates = candidate_embeddings / candidate_embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return queries @ candidates.T


if MAIN:
    tests.test_cosine_similarity_matrix(cosine_similarity_matrix)

# %%

def route_with_abstention(
    similarity: t.Tensor,
    *,
    threshold: float,
    min_margin: float,
    no_call_id: int,
    allowed_tools: t.Tensor | None = None,
) -> t.Tensor:
    """The best tool per request, or `no_call_id` when the top score or the top-two margin is too small."""
    scores = similarity.clone()
    if allowed_tools is not None:
        allowed = allowed_tools.to(device=scores.device, dtype=t.bool).expand_as(scores)
        scores = scores.masked_fill(~allowed, -t.inf)
    top_values, top_indices = scores.topk(k=2, dim=-1)
    confident = top_values[:, 0] >= threshold
    unambiguous = (top_values[:, 0] - top_values[:, 1]) >= min_margin
    return t.where(confident & unambiguous, top_indices[:, 0], t.full_like(top_indices[:, 0], no_call_id))


if MAIN:
    tests.test_route_with_abstention(route_with_abstention)

# %%

def routing_report(predictions: t.Tensor, labels: t.Tensor, *, no_call_id: int) -> RouterReport:
    """Tool accuracy, abstention accuracy and hallucination rate, each on its own slice of the labels."""
    tool = labels.ne(no_call_id)
    correct = predictions.eq(labels)
    return RouterReport(
        overall_accuracy=correct.float().mean().item(),
        tool_accuracy=correct[tool].float().mean().item(),
        abstention_accuracy=correct[~tool].float().mean().item(),
        hallucination_rate=predictions[~tool].ne(no_call_id).float().mean().item(),
    )


if MAIN:
    tests.test_routing_report(routing_report)

# %%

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

# %%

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

# %%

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

# %%

def embed(model, texts: list[str], *, dim: int, kind: str) -> t.Tensor:
    """Unit-length embeddings of `texts`, truncated to their first `dim` coordinates."""
    encode = model.encode_query if kind == "query" else model.encode_document
    vectors = t.as_tensor(encode(list(texts), convert_to_tensor=True)).float()[:, :dim]
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)


if MAIN:
    tests.test_embed(embed)

# %%

def calibrate_gates(
    similarity: t.Tensor, labels: t.Tensor, *, no_call_id: int, thresholds: t.Tensor, margins: t.Tensor
) -> tuple[float, float]:
    """The (threshold, min_margin) pair that maximizes balanced routing accuracy on these rows."""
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


if MAIN:
    tests.test_calibrate_gates(calibrate_gates, route_with_abstention)

# %%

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

# %%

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

# %%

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

# %%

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

# %%

def tool_choice_logit(model, prompt_ids: list[int], name_ids: list[list[int]]) -> t.Tensor:
    """Log-probability of each tool's name tokens after the prompt, shape (n_tools,)."""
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


if MAIN:
    tests.test_tool_choice_logit(tool_choice_logit)

# %%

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

# %%

def schema_token_attribution(model, prompt_ids: list[int], continuation_a: list[int], continuation_b: list[int]) -> t.Tensor:
    """Gradient x input of log p(a) - log p(b) for every prompt token, shape (len(prompt_ids),)."""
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


if MAIN:
    tests.test_schema_token_attribution(schema_token_attribution)

# %%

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

# %%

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

# %%

def tool_steering_direction(acts_a: t.Tensor, acts_b: t.Tensor) -> t.Tensor:
    """Difference of means between two sets of activations, shape (d_model,)."""
    return acts_a.mean(dim=0) - acts_b.mean(dim=0)


if MAIN:
    tests.test_tool_steering_direction(tool_steering_direction)

# %%

if MAIN:
    probe_accuracy = []
    for layer in range(states["weather_fit"].shape[1]):
        direction = tool_steering_direction(states["weather_fit"][:, layer], states["music_fit"][:, layer])
        midpoint = (states["weather_fit"][:, layer].mean(0) + states["music_fit"][:, layer].mean(0)) / 2
        weather_right = ((states["weather_eval"][:, layer] - midpoint) @ direction > 0).float().mean()
        music_right = 1 - ((states["music_eval"][:, layer] - midpoint) @ direction > 0).float().mean()
        probe_accuracy.append(((weather_right + music_right) / 2).item())
    print("held-out probe accuracy by layer:", [round(a, 2) for a in probe_accuracy])

# %%

def add_direction_hook(direction: t.Tensor, start: int):
    """A forward hook that adds `direction` to hidden states at positions >= start."""
    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = t.cat([hidden[:, :start], hidden[:, start:] + direction.to(hidden)], dim=1)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    return hook


if MAIN:
    tests.test_add_direction_hook(add_direction_hook)

# %%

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

# %%

my_claims = """
1.
2.
3.
"""

# %%

def shuffle_options(items: list[utils.McqItem], seed: int) -> list[utils.McqItem]:
    """The same questions with their options in a seeded random order, and `answer` remapped."""
    rng = random.Random(seed)
    shuffled = []
    for item in items:
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        shuffled.append(replace(item, options=tuple(item.options[j] for j in order), answer=order.index(item.answer)))
    return shuffled


if MAIN:
    tests.test_shuffle_options(shuffle_options)

# %%

def letter_predictions(last_logits: t.Tensor, letter_ids: list[int]) -> tuple[t.Tensor, t.Tensor]:
    """The best of the four letters per item, and whether a letter is the overall top token."""
    letters = t.tensor(letter_ids, device=last_logits.device)
    return last_logits[:, letters].argmax(dim=-1), t.isin(last_logits.argmax(dim=-1), letters)


if MAIN:
    tests.test_letter_predictions(letter_predictions)

# %%

def paired_bootstrap_difference(
    a: t.Tensor, b: t.Tensor, n_resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Observed mean of a - b and its 95% paired bootstrap interval."""
    difference = a.float().cpu() - b.float().cpu()
    generator = t.Generator().manual_seed(seed)
    indices = t.randint(0, len(difference), (n_resamples, len(difference)), generator=generator)
    means = difference[indices].mean(dim=1)
    return difference.mean().item(), means.quantile(0.025).item(), means.quantile(0.975).item()


if MAIN:
    tests.test_paired_bootstrap_difference(paired_bootstrap_difference)

# %%

def sequence_nll(logits: t.Tensor, ids: t.Tensor) -> t.Tensor:
    """Mean negative log-likelihood per predicted token, as a 0-d tensor."""
    return t.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, 1:])


if MAIN:
    tests.test_sequence_nll(sequence_nll)

# %%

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

# %%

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

# %%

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

# %%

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

# %%

if MAIN:
    fg_model.to(device)
    swap = [2, 3, 4, 5, 0, 1]
    swapped_tools = utils.tool_declarations(descriptions=[utils.TOOLS[utils.TOOL_NAMES[j]] for j in swap])
    swapped_choices = choose_tools([r for r, _ in tool_requests], swapped_tools)
    follows_name = sum(c == label for c, (_, label) in zip(swapped_choices, tool_requests)) / len(tool_requests)
    follows_description = sum(swap[c] == label for c, (_, label) in zip(swapped_choices, tool_requests)) / len(tool_requests)
    print(f"names and descriptions disagree: follows the name {follows_name:.3f}, "
          f"follows the description {follows_description:.3f}, neither {1 - follows_name - follows_description:.3f}")

# %%
