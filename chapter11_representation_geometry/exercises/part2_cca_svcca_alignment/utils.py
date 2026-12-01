"""Plumbing for [11.2] CCA, SVCCA and Representation Alignment: prompts, model loading, batching, the GPT-2 study and plots.

The methods the lesson teaches (whitening, CCA, Procrustes, ridge, KL, the transport hook, the name-change rate) are
written by you in the notebook. This module only runs them: the functions here take a `learner` namespace holding your
functions and call them.
"""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch as t

MODEL_ID = "gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
PYTHIA_ID = "EleutherAI/pythia-160m"
PYTHIA_REVISION = "50f5173d932e8e61f858120bcb800b97af589f46"
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"  # NeelNanda/pile-10k
BATCH_SIZE = 24
LAYER_PAIRS = [(2, 6), (4, 8), (6, 10)]  # residual-stream inputs of blocks, zero indexed
RANKS = [2, 4, 8, 16]
CCA_INPUT_CAP = 32  # principal components kept in each view before CCA, to limit the sample-dimension problem
SVCCA_VARIANCE = 0.99
RIDGE = 0.1
NULL_DRAWS = 16
NULL_SEED = 941
COLORS = {
    "cca": "#37688c",
    "svcca": "#925c9e",
    "procrustes": "#cd8738",
    "shuffled_cca": "#b64e32",
    "ridge": "#438579",
    "donor": "#315845",
    "unchanged": "#999999",
}
LABELS = {
    "baseline": "Unchanged",
    "cca": "CCA",
    "svcca": "SVCCA",
    "procrustes": "Procrustes",
    "ridge": "Ridge",
    "shuffled_cca": "Shuffled CCA",
    "native_donor": "Actual donor",
}

# --- Indirect-object prompts ---------------------------------------------------------------------------------------------

NAMES = tuple("Mary John Tom James Sarah Daniel David Emily Michael Robert Lisa Alice Anne Paul Mark Susan".split())
TRAIN_TEMPLATES = (
    "When {a} and {b} went to the store, {b} gave a book to",
    "After {a} and {b} visited the park, {b} handed a drink to",
    "{a} and {b} were at the office. {b} gave a letter to",
)
DEVELOPMENT_TEMPLATES = (
    "While {a} and {b} were at the school, {b} gave a pen to",
    "When {a} and {b} arrived at the station, {b} handed a ticket to",
)
FINAL_TEMPLATES = (
    "After {a} and {b} went to the cafe, {b} gave a cup to",
    "{a} and {b} met at the library. {b} handed a notebook to",
    "When {a} and {b} visited the garden, {b} gave a flower to",
)


def paired_rows(split: str) -> list[dict]:
    """Prompts in role-reversed pairs: the model should name `recipient`; its donor partner swaps the two names.

    `train` and `development` use the first twelve names; `final` uses all sixteen, so 30 of its 96 prompts hold a
    name the fit never saw. Templates never overlap between splits.
    """
    templates, count = {
        "train": (TRAIN_TEMPLATES, 12),
        "development": (DEVELOPMENT_TEMPLATES, 12),
        "final": (FINAL_TEMPLATES, 16),
    }[split]
    rows = []
    for template_index, template in enumerate(templates):
        for pair in range(count):
            left, right = NAMES[pair], NAMES[(pair + 1) % count]
            for orientation in (0, 1):
                a, b = (left, right) if orientation == 0 else (right, left)
                rows.append(
                    {
                        "id": f"{split}/template{template_index}/pair{pair}/orientation{orientation}",
                        "split": split,
                        "template": template_index,
                        "pair": pair,
                        "orientation": orientation,
                        "recipient": a,
                        "subject": b,
                        "prompt": template.format(a=a, b=b),
                        "word_seen_in_training": a in NAMES[:12] and b in NAMES[:12],
                    }
                )
    return rows


def donor_indices(rows: list[dict]) -> list[int]:
    """For each prompt, the index of its role-reversed partner (the same names, swapped)."""
    lookup = {(r["template"], r["pair"], r["orientation"]): i for i, r in enumerate(rows)}
    if len(lookup) != len(rows):
        raise ValueError("Prompts must be unique.")
    return [lookup[r["template"], r["pair"], r["orientation"] ^ 1] for r in rows]


# --- Loading, batching and the provided hooks ----------------------------------------------------------------------------


def load_gpt2():
    """Pinned GPT-2 small on the CPU (eager attention, float32) and its left-padding tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.float32, attn_implementation="eager").cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


def encode_rows(tokenizer, rows: list[dict], batch_size: int = BATCH_SIZE) -> list[dict]:
    """Left-padded batches. Position ids follow the attention mask, so padding never shifts a prompt's positions.

    The last position of every row is then the one that predicts the answer.
    """
    batches = []
    for start in range(0, len(rows), batch_size):
        batch = tokenizer([r["prompt"] for r in rows[start : start + batch_size]], return_tensors="pt", padding=True)
        if not batch["attention_mask"][:, -1].all():
            raise ValueError("Use left padding before reading the last position.")
        batch["position_ids"] = (batch["attention_mask"].long().cumsum(1) - 1).clamp_min(0)
        batches.append(dict(batch))
    return batches


def block_list(model) -> list:
    """The residual-stream boundaries: the input of each block, then the final layer norm's input."""
    if model.config.model_type == "gpt2":
        return [*model.transformer.h, model.transformer.ln_f]
    return [*model.gpt_neox.layers, model.gpt_neox.final_layer_norm]


def name_ids(tokenizer, rows: list[dict], field: str) -> t.Tensor:
    """The (single) output token of each row's `recipient` or `subject` name, with a leading space."""
    ids = [tokenizer.encode(" " + r[field], add_special_tokens=False) for r in rows]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Names must be single output tokens.")
    return t.tensor([i[0] for i in ids])


@t.inference_mode()
def capture_rows(model, batches: list[dict]) -> SimpleNamespace:
    """Run the prompts once. Keeps the last position's residual at every block input, and the answer logits.

    Every hook is removed in a `finally` block, including if a forward pass fails.
    """
    boundaries = block_list(model)
    hidden, logits = [], []
    for batch in batches:
        cache, handles = {}, []

        def make_hook(index):
            def hook(module, args):
                cache[index] = args[0][:, -1].detach().clone()

            return hook

        try:
            for index, block in enumerate(boundaries):
                handles.append(block.register_forward_pre_hook(make_hook(index)))
            logits.append(model(**batch, use_cache=False).logits[:, -1].float())
        finally:
            for handle in handles:
                handle.remove()
        hidden.append(t.stack([cache[i] for i in range(len(boundaries))], 1))
    return SimpleNamespace(activations=t.cat(hidden), logits=t.cat(logits))


def replace_hook(replacement: t.Tensor):
    """A forward pre-hook that puts `replacement` ([batch, width]) in place of the last position's input."""

    def hook(module, args):
        changed = args[0].clone()
        changed[:, -1] = replacement.to(changed)
        return (changed, *args[1:])

    return hook


@t.inference_mode()
def run_with_hook(model, batches: list[dict], layer: int, make_hook) -> t.Tensor:
    """Answer logits with `make_hook(start, stop)` registered on the input of block `layer` for each batch."""
    block = block_list(model)[layer]
    logits, start = [], 0
    for batch in batches:
        stop = start + len(batch["input_ids"])
        handle = block.register_forward_pre_hook(make_hook(start, stop))
        try:
            logits.append(model(**batch, use_cache=False).logits[:, -1].float())
        finally:
            handle.remove()
        start = stop
    return t.cat(logits)


def transported_logits(model, batches, layer, mapping, delta, learner) -> t.Tensor:
    """Run the model with your `transport_hook` adding `delta @ mapping` to the layer input at the last position."""
    return run_with_hook(model, batches, layer, lambda start, stop: learner.transport_hook(mapping, delta[start:stop]))


# --- The study ----------------------------------------------------------------------------------------------------------


def fit_candidates(learner, x: t.Tensor, y: t.Tensor) -> list[dict]:
    """Every candidate map from source states `x` to target states `y`. Parameters are learned from training rows only."""
    candidates = []
    eye = t.eye(x.shape[1], device=x.device, dtype=x.dtype)
    cca = learner.fit_cca(x, y, max_rank=CCA_INPUT_CAP)
    svcca = learner.fit_cca(x, y, variance_fraction=SVCCA_VARIANCE)
    shuffled = learner.fit_cca(x, y[t.randperm(len(y), generator=t.Generator().manual_seed(910))], max_rank=CCA_INPUT_CAP)
    for requested in RANKS:
        for method, fit in [("cca", cca), ("svcca", svcca), ("shuffled_cca", shuffled)]:
            k = min(requested, len(fit["correlations"]))
            candidates.append(
                {
                    "name": f"{method}_rank{requested}",
                    "method": method,
                    "requested_rank": requested,
                    "effective_rank": k,
                    "map": learner.cca_difference_transport(eye, fit, k),
                    "fit": fit,
                }
            )
        px = learner.svd_whitener(x, max_rank=requested)
        py = learner.svd_whitener(y, max_rank=requested)
        k = min(px["retained_rank"], py["retained_rank"])
        bx, by = px["basis"][:, :k], py["basis"][:, :k]
        rigid = learner.fit_procrustes((x - px["mean"]) @ bx, (y - py["mean"]) @ by)
        candidates.append(
            {
                "name": f"procrustes_rank{requested}",
                "method": "procrustes",
                "requested_rank": requested,
                "effective_rank": k,
                "map": bx @ rigid["rotation"] @ by.T,
            }
        )
    ridge = learner.fit_ridge_transport(x, y, RIDGE)
    candidates.append(
        {
            "name": f"ridge_{RIDGE}",
            "method": "ridge",
            "requested_rank": None,
            "effective_rank": int(t.linalg.matrix_rank(ridge["weights"])),
            "map": ridge["weights"],
        }
    )
    return candidates


def summarise(learner, logits, native_logits, recipient_ids, subject_ids, seen) -> SimpleNamespace:
    """Per-prompt KL to the actual donor and winning token, and the name-change rate on all, seen-name and new-name prompts."""
    return SimpleNamespace(
        kl=learner.distribution_kl(native_logits, logits),
        top=logits.argmax(-1),
        name_rate=learner.name_change_rate(logits, subject_ids),
        name_rate_seen=learner.name_change_rate(logits[seen], subject_ids[seen]),
        name_rate_unseen=learner.name_change_rate(logits[~seen], subject_ids[~seen]),
        original_rate=learner.name_change_rate(logits, recipient_ids),
    )


def run_study(model, tokenizer, learner, progress=print) -> SimpleNamespace:
    """Fit every candidate on the training prompts, choose ranks on the development prompts, test on the final prompts."""
    rows = {split: paired_rows(split) for split in ("train", "development", "final")}
    if len({r["prompt"] for split in rows.values() for r in split}) != sum(map(len, rows.values())):
        raise ValueError("Prompt splits overlap.")
    batches = {split: encode_rows(tokenizer, split_rows) for split, split_rows in rows.items()}
    captured = {split: capture_rows(model, batches[split]) for split in rows}
    donors = {split: t.tensor(donor_indices(split_rows)) for split, split_rows in rows.items()}
    recipient_ids = name_ids(tokenizer, rows["final"], "recipient")
    subject_ids = name_ids(tokenizer, rows["final"], "subject")
    seen = t.tensor([r["word_seen_in_training"] for r in rows["final"]])
    study = SimpleNamespace(rows=rows, captured=captured, donors=donors, seen=seen, pairs={}, recipient_ids=recipient_ids, subject_ids=subject_ids)
    for pair_index, (source_layer, target_layer) in enumerate(LAYER_PAIRS):
        key = f"{source_layer}_to_{target_layer}"
        x = captured["train"].activations[:, source_layer].double()
        y = captured["train"].activations[:, target_layer].double()
        candidates = fit_candidates(learner, x, y)
        # Development prompts: the rank of each method is chosen here, never on the final prompts.
        dev = captured["development"].activations
        dev_donor = dev[:, :, :][donors["development"]]
        dev_delta = dev[donors["development"], source_layer].double() - dev[:, source_layer].double()
        dev_native = run_with_hook(model, batches["development"], target_layer, lambda a, b: replace_hook(dev_donor[a:b, target_layer]))
        dev_kl = {}
        for candidate in candidates:
            logits = transported_logits(model, batches["development"], target_layer, candidate["map"], dev_delta, learner)
            dev_kl[candidate["name"]] = float(learner.distribution_kl(dev_native, logits).mean())
        selected = {m: min((c for c in candidates if c["method"] == m), key=lambda c: (dev_kl[c["name"]], c["name"]))["name"] for m in ("cca", "svcca", "procrustes", "shuffled_cca")}
        # Final prompts.
        final = captured["final"].activations
        target = final[:, target_layer]
        delta = final[donors["final"], source_layer].double() - final[:, source_layer].double()
        native = run_with_hook(model, batches["final"], target_layer, lambda a, b: replace_hook(final[donors["final"]][a:b, target_layer]))
        noop = run_with_hook(model, batches["final"], target_layer, lambda a, b: replace_hook(target[a:b]))
        if not t.equal(noop, captured["final"].logits):
            raise ValueError("Putting each prompt's own activation back must not change its logits.")
        conditions = {
            "baseline": summarise(learner, captured["final"].logits, native, recipient_ids, subject_ids, seen),
            "native_donor": summarise(learner, native, native, recipient_ids, subject_ids, seen),
        }
        stats = {}
        for candidate in candidates:
            logits = transported_logits(model, batches["final"], target_layer, candidate["map"], delta, learner)
            conditions[candidate["name"]] = summarise(learner, logits, native, recipient_ids, subject_ids, seen)
            if "fit" in candidate:
                k = candidate["effective_rank"]
                stats[candidate["name"]] = (candidate["fit"]["correlations"][:k], learner.heldout_correlations(final[:, source_layer].double(), final[:, target_layer].double(), candidate["fit"])[:k])
        eye = t.eye(target.shape[1], dtype=t.float64)
        chosen = next(c for c in candidates if c["name"] == selected["cca"])
        norm = (delta @ chosen["map"]).norm(dim=-1, keepdim=True)
        random_edits = []
        for draw in range(NULL_DRAWS):
            direction = t.randn(target.shape, generator=t.Generator().manual_seed(NULL_SEED + pair_index * 100 + draw), dtype=t.float64)
            noise = direction / direction.norm(dim=-1, keepdim=True) * norm
            logits = transported_logits(model, batches["final"], target_layer, eye, noise, learner)
            random_edits.append(summarise(learner, logits, native, recipient_ids, subject_ids, seen))
        study.pairs[key] = SimpleNamespace(
            source_layer=source_layer, target_layer=target_layer, candidates=candidates, dev_kl=dev_kl, selected=selected,
            conditions=conditions, random=random_edits, correlations=stats, native_logits=native,
        )
        progress(f"{source_layer} -> {target_layer}: {len(candidates)} candidates and {NULL_DRAWS} random edits tested on {len(rows['final'])} prompts")
    return study


def mean_kl(study, key: str, condition: str, mask: t.Tensor | None = None) -> float:
    kl = study.pairs[key].conditions[condition].kl
    return float((kl if mask is None else kl[mask]).mean())


def random_values(study, key: str, field: str, mask: t.Tensor | None = None) -> list[float]:
    """One value per random draw, over all (or the masked) final prompts."""
    if field == "kl":
        return [float((c.kl if mask is None else c.kl[mask]).mean()) for c in study.pairs[key].random]
    return [getattr(c, field) for c in study.pairs[key].random]


# --- Plots --------------------------------------------------------------------------------------------------------------


def plot_correlations(study) -> None:
    """Signed correlations of the fixed canonical directions on the final prompts (solid) and training prompts (dashed)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, (key, pair) in zip(axes, study.pairs.items()):
        for method in ("cca", "svcca", "shuffled_cca"):
            train, final = pair.correlations[pair.selected[method] if method != "svcca" else f"svcca_rank{max(RANKS)}"]
            ax.plot(range(1, len(train) + 1), train, "--", alpha=0.5, color=COLORS[method])
            ax.plot(range(1, len(final) + 1), final, "o-", markersize=3, color=COLORS[method], label=LABELS[method])
        ax.axhline(0, color="#999", linewidth=0.8)
        ax.set(title=key.replace("_to_", " → "), xlabel="Canonical pair (training order)", ylabel="Signed correlation", ylim=(-1.05, 1.05))
        ax.legend(fontsize=8)
    fig.suptitle("The fitted coordinates on final prompts (solid) and on training prompts (dashed)")
    plt.show()


def plot_signature(study) -> None:
    """Top row: KL to the actual donor against transport rank. Bottom row: how often the model says the other name."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    conditions = ["baseline", "cca", "svcca", "procrustes", "ridge", "shuffled_cca", "native_donor"]
    for column, (key, pair) in enumerate(study.pairs.items()):
        ax = axes[0, column]
        for method in ("cca", "svcca", "procrustes", "shuffled_cca"):
            runs = [c for c in pair.candidates if c["method"] == method]
            ax.plot([c["requested_rank"] for c in runs], [mean_kl(study, key, c["name"]) for c in runs], "o-", color=COLORS[method], label=LABELS[method])
        ax.axhline(mean_kl(study, key, "baseline"), color="#333", linestyle="--", label="Unchanged")
        ax.axhline(mean_kl(study, key, f"ridge_{RIDGE}"), color=COLORS["ridge"], linestyle=":", label="Ridge")
        ax.axhline(0, color=COLORS["donor"], linewidth=0.8, label="Actual donor")
        ax.scatter(np.linspace(15.2, 16.8, NULL_DRAWS), random_values(study, key, "kl"), s=12, color="#999", label=f"{NULL_DRAWS} same-norm random edits")
        ax.set(title=key.replace("_to_", " → "), xlabel="Transport rank", ylabel="Mean KL to the actual donor (nats)", xticks=RANKS)
        ax = axes[1, column]
        chosen = {"cca": pair.selected["cca"], "svcca": pair.selected["svcca"], "procrustes": pair.selected["procrustes"], "shuffled_cca": pair.selected["shuffled_cca"], "ridge": f"ridge_{RIDGE}"}
        names = [chosen.get(c, c) for c in conditions]
        values = [pair.conditions[n].name_rate for n in names]
        ax.bar(range(len(values)), values, color=[COLORS.get(c, COLORS["unchanged"]) if c != "native_donor" else COLORS["donor"] for c in conditions])
        ax.scatter(np.linspace(-0.25, 0.25, NULL_DRAWS), random_values(study, key, "name_rate"), s=9, color="#222", label=f"{NULL_DRAWS} same-norm random edits")
        ax.set(title=key.replace("_to_", " → ") + f"\nThe original answer is right on {pair.conditions['baseline'].original_rate:.0%}", ylabel="Share of prompts where the other name wins", ylim=(0, 1))
        ax.set_xticks(range(len(values)), [LABELS[c] for c in conditions], rotation=40, ha="right")
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].legend(fontsize=7)
    fig.suptitle("Top: how close each map gets to the actual donor. Bottom: whether the model then says the other name")
    plt.show()


def plot_gallery(study, tokenizer, key: str = "6_to_10", indices=(0, 1, 2, 3, 22, 23, 24, 25)) -> None:
    """The winning next token under each condition for a fixed set of prompts; green where it agrees with the actual donor."""
    pair = study.pairs[key]
    rows = study.rows["final"]
    conditions = ["baseline", pair.selected["cca"], pair.selected["svcca"], pair.selected["procrustes"], f"ridge_{RIDGE}", pair.selected["shuffled_cca"], "native_donor"]
    labels = [LABELS[c] for c in ("baseline", "cca", "svcca", "procrustes", "ridge", "shuffled_cca", "native_donor")]
    tokens = t.stack([pair.conditions[c].top[list(indices)] for c in conditions], 1)
    agreement = tokens.eq(pair.conditions["native_donor"].top[list(indices)][:, None])
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    ax.grid(False)
    ax.imshow(agreement.numpy(), vmin=0, vmax=1, cmap=plt.matplotlib.colors.ListedColormap(["#f4dfce", "#d4e5dc"]), aspect="auto")
    for row in range(len(indices)):
        for column in range(len(conditions)):
            ax.text(column, row, repr(tokenizer.decode(int(tokens[row, column]))), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_yticks(range(len(indices)), [f"{i:02d}: {rows[i]['recipient']} → {rows[i]['subject']}" for i in indices])
    ax.set(title="Actual next tokens at 6 → 10 (green: agrees with the actual donor, orange: differs)", ylabel="Requested name change")
    plt.show()


def plot_by_name_exposure(study, key: str = "6_to_10") -> None:
    """KL to the actual donor on prompts with training names (left) and with names the fit never saw (right)."""
    pair = study.pairs[key]
    conditions = ["baseline", pair.selected["cca"], pair.selected["svcca"], pair.selected["procrustes"], f"ridge_{RIDGE}", pair.selected["shuffled_cca"], "native_donor"]
    labels = [LABELS[c] for c in ("baseline", "cca", "svcca", "procrustes", "ridge", "shuffled_cca", "native_donor")]
    colors = [COLORS["unchanged"], COLORS["cca"], COLORS["svcca"], COLORS["procrustes"], COLORS["ridge"], COLORS["shuffled_cca"], COLORS["donor"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True, sharey=True)
    for ax, group, title in zip(axes, (study.seen, ~study.seen), ("Training names", "Includes new names")):
        values = [mean_kl(study, key, c, group) for c in conditions]
        ax.bar(range(len(values)), values, color=colors)
        ax.scatter(np.linspace(-0.25, 0.25, NULL_DRAWS), random_values(study, key, "kl", group), s=12, color="#222", label=f"{NULL_DRAWS} same-norm random edits")
        ax.set(title=f"{title} ({int(group.sum())} prompts)", ylabel="Mean KL to the actual donor (nats)")
        ax.set_xticks(range(len(values)), labels, rotation=30, ha="right")
    axes[0].legend(fontsize=8)
    fig.suptitle("6 → 10 transport on new templates, separated by name exposure")
    plt.show()


def play_row(model, tokenizer, study, learner, row_index: int, key: str, rank: int) -> dict:
    """Two fresh forward passes for the Try it cell: one prompt and its donor, then four interventions on the prompt."""
    pair = study.pairs[key]
    rows = study.rows["final"]
    donor_index = study.donors["final"][row_index].item()
    two = [rows[row_index], rows[donor_index]]
    batches = encode_rows(tokenizer, two, batch_size=2)
    captured = capture_rows(model, batches)
    x = captured.activations[:, pair.source_layer].double()
    y = captured.activations[:, pair.target_layer]
    fit = next(c["fit"] for c in pair.candidates if c["name"] == pair.selected["cca"])
    difference = learner.cca_difference_transport(x[1:2] - x[0:1], fit, rank)
    direction = t.randn(difference.shape, generator=t.Generator().manual_seed(987), dtype=difference.dtype)
    random_difference = direction / direction.norm() * difference.norm()
    one = encode_rows(tokenizer, [two[0]], batch_size=1)
    logits = {"Unchanged": captured.logits[0:1]}
    for label, make_hook in [
        ("Transported", lambda a, b: learner.transport_hook(t.eye(x.shape[1], dtype=x.dtype), difference)),
        ("Same-norm random", lambda a, b: learner.transport_hook(t.eye(x.shape[1], dtype=x.dtype), random_difference)),
        ("Actual donor", lambda a, b: replace_hook(y[1:2])),
    ]:
        logits[label] = run_with_hook(model, one, pair.target_layer, make_hook)
    return {"rows": two, "logits": logits}


def plot_play(tokenizer, played: dict, title: str) -> None:
    """Full-vocabulary probabilities of the two names and each condition's top tokens, for one prompt."""
    recipient, subject = played["rows"][0]["recipient"], played["rows"][0]["subject"]
    names = [tokenizer.encode(" " + n, add_special_tokens=False)[0] for n in (recipient, subject)]
    chosen = sorted(set(names + [int(i) for logits in played["logits"].values() for i in logits[0].topk(4).indices]))
    fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    for i, (label, logits) in enumerate(played["logits"].items()):
        ax.bar(np.arange(len(chosen)) + (i - 1.5) * 0.2, logits[0].softmax(-1)[chosen].tolist(), width=0.2, label=label)
    ax.set_xticks(range(len(chosen)), [repr(tokenizer.decode(i)) for i in chosen], rotation=25, ha="right")
    ax.set(ylabel="Full-vocabulary probability", title=title)
    ax.legend(fontsize=8)
    plt.show()


# --- Bonus: two models, no pairing -----------------------------------------------------------------------------------------

@t.inference_mode()
def sentence_states(model_id: str, revision: str, sentences: list[str], layer: int, batch_size: int = 100) -> t.Tensor:
    """Each sentence's residual state at the output of block `layer`, averaged over its tokens (the first token excluded)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=t.float32).cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pooled = []
    for start in range(0, len(sentences), batch_size):
        batch = tokenizer(sentences[start : start + batch_size], return_tensors="pt", padding=True)
        hidden = model(**batch, output_hidden_states=True).hidden_states[layer]
        mask = batch["attention_mask"].clone().float()
        mask[:, 0] = 0  # the first token of a GPT-style model holds a huge, content-free state
        pooled.append((hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))
    return t.cat(pooled).double()


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: int, q5: float) -> None:
    """One panel per quiz question: the runs that make the key."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), constrained_layout=True)
    axes[0].bar(range(len(q1)), list(q1.values()), color="#37688c")
    axes[0].set_xticks(range(len(q1)), list(q1.keys()))
    axes[0].set(title="Q1: correlations above 0.99 (median of 5 seeds)", ylabel="Count (of 16)", ylim=(0, 16))
    axes[1].bar(range(len(q2)), list(q2.values()), color="#b64e32")
    axes[1].set_xticks(range(len(q2)), list(q2.keys()))
    axes[1].set(title="Q2: rank-16 CCA, other name wins", ylabel="Prompts (of 96)", ylim=(0, 96))
    axes[2].bar(range(len(q3)), list(q3.values()), color="#925c9e")
    axes[2].set_xticks(range(len(q3)), ["A: rank 4", "B: rank 16", "C: rank 64"])
    axes[2].set(title="Q3: KL to the actual donor, 6 → 10", ylabel="Mean KL (nats)")
    axes[3].bar([0], [q4], color="#cd8738")
    axes[3].set(title="Q4: canonical pairs at 90% variance", ylabel="Pairs kept", xticks=[], ylim=(0, 10))
    axes[4].bar([0], [q5], color="#438579")
    axes[4].set(title="Q5: ridge on the 30 new-name prompts", ylabel="Share turned to the other name", xticks=[], ylim=(0, 1))
    plt.show()
