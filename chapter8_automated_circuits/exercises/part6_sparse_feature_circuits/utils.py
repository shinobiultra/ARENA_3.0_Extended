"""Plumbing for 8.6: the planted toy, GPT-2 with its residual SAEs, agreement prompts and Bias in Bios."""

from __future__ import annotations

import torch as t

# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the planted circuit
# ---------------------------------------------------------------------------------------------------------------------

# Six source features feed four receiver features. Source 0 -> receiver 0 and source 1 -> receiver 1 are the planted
# circuit. The others are nuisance edges that carry the same value in the clean and the corrupt run, or nothing.
TOY_EDGES = t.tensor(
    [
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.3, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
TOY_CLEAN = t.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
TOY_CORRUPT = t.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
TOY_READOUT = t.tensor([1.0, -1.0, 0.0, 0.0])


def toy_metric(receivers: t.Tensor, scale: float = 1.0) -> t.Tensor:
    """Readout of the four receiver values: sum_j v_j tanh(scale * r_j). `scale` sets how saturated the readout is."""
    return (TOY_READOUT * t.tanh(scale * receivers)).sum(-1)


# ---------------------------------------------------------------------------------------------------------------------
# Parts 2 and 3: GPT-2 Small, its residual SAEs and the data
# ---------------------------------------------------------------------------------------------------------------------

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SAE_REPO = "jbloom/GPT2-Small-SAEs-Reformatted"  # SAELens's "gpt2-small-res-jb" release
SAE_REVISION = "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"
N_LAYERS = 12

# Nouns whose singular and plural are each one GPT-2 token (checked in `agreement_prompts`).
SUBJECTS = [
    "key", "author", "farmer", "pilot", "teacher", "doctor", "lawyer", "surgeon", "senator", "painter",
    "driver", "player", "guard", "clerk", "student", "manager", "worker", "child", "artist", "writer",
    "chef", "actor", "nurse", "judge", "expert", "critic", "owner", "dancer", "singer", "officer",
]  # fmt: skip
OBJECTS = ["cabinet", "building", "garden", "window", "kitchen", "office", "street", "bridge", "castle", "library"]
PREPOSITIONS = ["to", "near", "behind", "beside", "from", "inside"]
RELATIVE_CLAUSES = ["I saw", "we found", "they lost", "you bought", "she left", "he took", "we made", "I owned"]

BIAS_IN_BIOS = ("LabHC/bias_in_bios", "052f01de644dba841176e0449528b41f27d94a61")
PROFESSOR, NURSE = 21, 13


def load_gpt2(device: str):
    from sae_lens import SAETransformerBridge

    model = SAETransformerBridge.boot_transformers("gpt2", revision=GPT2_REVISION, device=device)
    model.enable_compatibility_mode()
    return model.eval().requires_grad_(False)


def load_saes(device: str, layers: range | list[int] = range(N_LAYERS)):
    """The released `gpt2-small-res-jb` residual-stream SAEs, one per layer, on `blocks.{layer}.hook_resid_pre`."""
    from huggingface_hub import snapshot_download
    from sae_lens import SAE

    hooks = [f"blocks.{layer}.hook_resid_pre" for layer in layers]
    if not hooks:
        return []
    path = snapshot_download(SAE_REPO, revision=SAE_REVISION, allow_patterns=[f"{hook}/*" for hook in hooks])
    return [SAE.load_from_disk(f"{path}/{hook}", device=str(device)).eval().requires_grad_(False) for hook in hooks]


def agreement_prompts(model, kind: str = "prep", n: int = 120, seed: int = 0):
    """Plural-subject prompts and their singular-subject corrupt twins, all the same length.

    kind="prep":  "The keys to the cabinet" / "The key to the cabinet", next token " are" vs " is".
    kind="rel":   "The keys that I saw" ... a relative clause instead of a prepositional phrase (same length).
    Returns (clean_tokens, corrupt_tokens, are_id, is_id).
    """
    tokenizer = model.tokenizer
    generator = t.Generator().manual_seed(seed)

    def one_token(word: str) -> bool:
        return len(tokenizer.encode(" " + word, add_special_tokens=False)) == 1

    subjects = [s for s in SUBJECTS if one_token(s) and one_token(s + "s")]
    objects = [o for o in OBJECTS if one_token(o)]
    rows = []
    for _ in range(10 * n):
        subject = subjects[int(t.randint(len(subjects), (), generator=generator))]
        obj = objects[int(t.randint(len(objects), (), generator=generator))]
        prep = PREPOSITIONS[int(t.randint(len(PREPOSITIONS), (), generator=generator))]
        if kind == "prep":
            tail = f" {prep} the {obj}"
        elif kind == "rel":
            tail = f" that {RELATIVE_CLAUSES[int(t.randint(len(RELATIVE_CLAUSES), (), generator=generator))]}"
        else:
            raise ValueError(kind)
        clean = f"The {subject}s{tail}"
        corrupt = f"The {subject}{tail}"
        if (clean, corrupt) not in rows:
            rows.append((clean, corrupt))
        if len(rows) == n:
            break
    clean_tokens = model.to_tokens([c for c, _ in rows])
    corrupt_tokens = model.to_tokens([c for _, c in rows])
    assert clean_tokens.shape == corrupt_tokens.shape, "plural and singular must tokenize to the same length"
    are_id, is_id = (
        tokenizer.encode(" are", add_special_tokens=False)[0],
        tokenizer.encode(" is", add_special_tokens=False)[0],
    )
    return clean_tokens, corrupt_tokens, are_id, is_id


def agreement_metric(logits: t.Tensor, are_id: int, is_id: int) -> t.Tensor:
    """logit(' are') - logit(' is') at the last position, per prompt."""
    return logits[:, -1, are_id] - logits[:, -1, is_id]


def resid_gradients_at(model, clean_tokens, corrupt_tokens, alpha, metric_fn):
    """Gradient of the metric (summed over prompts) with respect to every layer's `resid_pre`.

    The run is on the corrupt tokens with the token embeddings moved a fraction `alpha` of the way to the clean ones.
    Returns {layer: (batch, seq, d_model)}.
    """
    clean_embed = model.embed(clean_tokens).detach()
    corrupt_embed = model.embed(corrupt_tokens).detach()
    interpolated = (corrupt_embed + alpha * (clean_embed - corrupt_embed)).requires_grad_(True)
    resids = {}

    def keep(act, hook):
        act.retain_grad()
        resids[hook.layer()] = act
        return act

    hooks = [(f"blocks.{layer}.hook_resid_pre", keep) for layer in range(N_LAYERS)]
    hooks.append(("hook_embed", lambda act, hook: interpolated))
    with t.enable_grad():
        logits = model.run_with_hooks(corrupt_tokens, fwd_hooks=hooks)
        metric_fn(logits).sum().backward()
    return {layer: act.grad.detach() for layer, act in resids.items()}


@t.inference_mode()
def resid_cache(model, tokens) -> dict[int, t.Tensor]:
    """`resid_pre` of every layer, {layer: (batch, seq, d_model)}."""
    names = [f"blocks.{layer}.hook_resid_pre" for layer in range(N_LAYERS)]
    _, cache = model.run_with_cache(tokens, names_filter=names)
    return {layer: cache[f"blocks.{layer}.hook_resid_pre"].clone() for layer in range(N_LAYERS)}


@t.inference_mode()
def exact_node_effects(model, saes, clean_tokens, corrupt_tokens, nodes, metric_fn) -> t.Tensor:
    """Exact effect of patching each (layer, position, feature) node to its corrupt value in the clean run.

    The effect is mean(metric(clean) - metric(patched)) over the prompts.
    """
    corrupt = resid_cache(model, corrupt_tokens)
    base = metric_fn(model(clean_tokens))
    effects = []
    for layer, position, feature in nodes:
        sae = saes[layer]
        f_corrupt = sae.encode(corrupt[layer])[:, position, feature]

        def hook(resid, hook, sae=sae, position=position, feature=feature, f_corrupt=f_corrupt):
            f_clean = sae.encode(resid)[:, position, feature]
            resid = resid.clone()
            resid[:, position] += (f_corrupt - f_clean)[:, None] * sae.W_dec[feature]
            return resid

        patched = metric_fn(model.run_with_hooks(clean_tokens, fwd_hooks=[(f"blocks.{layer}.hook_resid_pre", hook)]))
        effects.append((base - patched).mean())
    return t.stack(effects)


def bios_slice(split: str, max_per_group: int | None = None, seed: int = 0):
    """Bias in Bios biographies of professors and nurses: (texts, profession (1 = professor), gender (1 = female))."""
    from datasets import load_dataset

    data = load_dataset(BIAS_IN_BIOS[0], split=split, revision=BIAS_IN_BIOS[1])
    keep = [i for i, p in enumerate(data["profession"]) if p in (PROFESSOR, NURSE)]
    texts = [data["hard_text"][i] for i in keep]
    profession = t.tensor([int(data["profession"][i] == PROFESSOR) for i in keep])
    gender = t.tensor([int(data["gender"][i]) for i in keep])
    if max_per_group is not None:
        generator = t.Generator().manual_seed(seed)
        chosen = []
        for prof in (0, 1):
            for gen in (0, 1):
                idx = ((profession == prof) & (gender == gen)).nonzero().squeeze(1)
                chosen.append(idx[t.randperm(len(idx), generator=generator)[:max_per_group]])
        chosen = t.cat(chosen).sort().values
        texts = [texts[i] for i in chosen]
        profession, gender = profession[chosen], gender[chosen]
    return texts, profession, gender


@t.inference_mode()
def pooled_bios_activations(model, sae, texts: list[str], layer: int, max_len: int = 128, batch_size: int = 64):
    """Mean over real tokens (BOS and padding excluded) of the residual stream and of the SAE features at `layer`.

    Returns (resid (n, d_model), features (n, d_sae)). The decoder is linear, so
    mean(resid) = mean(features) @ W_dec + b_dec + mean(error).
    """
    name = f"blocks.{layer}.hook_resid_pre"
    pad = model.tokenizer.pad_token_id if model.tokenizer.pad_token_id is not None else model.tokenizer.eos_token_id
    resids, features = [], []
    for start in range(0, len(texts), batch_size):
        tokens = model.to_tokens(texts[start : start + batch_size], truncate=True)[:, :max_len]
        tokens = tokens.to(model.cfg.device)
        _, cache = model.run_with_cache(tokens, names_filter=name, stop_at_layer=layer + 1)
        resid = cache[name].float()
        mask = (tokens != pad).float()[..., None]
        count = mask.sum(1).clamp(min=1)
        resids.append((resid * mask).sum(1) / count)
        features.append((sae.encode(resid) * mask).sum(1) / count)
    return t.cat(resids), t.cat(features)


@t.inference_mode()
def feature_contexts(
    model, sae, texts: list[str], feature_ids: list[int], layer: int, max_len: int = 128, top: int = 3
):
    """For each feature, its most frequent firing tokens and its top examples as (activation, context) pairs."""
    name = f"blocks.{layer}.hook_resid_pre"
    best = {f: [] for f in feature_ids}
    counts = {f: {} for f in feature_ids}
    idx = t.tensor(feature_ids, device=model.cfg.device)
    for start in range(0, len(texts), 64):
        tokens = model.to_tokens(texts[start : start + 64], truncate=True)[:, :max_len].to(model.cfg.device)
        _, cache = model.run_with_cache(tokens, names_filter=name, stop_at_layer=layer + 1)
        acts = sae.encode(cache[name].float())[..., idx]
        for j, feature in enumerate(feature_ids):
            values, flat = acts[:, :, j].flatten().topk(min(8, acts[:, :, j].numel()))
            for value, position in zip(values.tolist(), flat.tolist()):
                if value <= 0:
                    continue
                row, col = divmod(position, tokens.shape[1])
                piece = model.to_string(tokens[row, max(1, col - 6) : col + 1])
                word = model.to_string(tokens[row, col : col + 1])
                best[feature].append((value, piece))
                counts[feature][word] = counts[feature].get(word, 0) + 1
    out = {}
    for feature in feature_ids:
        examples = sorted(best[feature], reverse=True)[:top]
        words = sorted(counts[feature].items(), key=lambda kv: -kv[1])[:4]
        out[feature] = {"tokens": [w for w, _ in words], "examples": examples}
    return out
