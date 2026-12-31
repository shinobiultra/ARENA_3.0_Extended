"""9.6's exercise tests must pass the solutions and fail deliberately wrong variants of each method.

Runs on CPU with a tiny random TransformerBridge that uses GPT-2's tokenizer, so no model weights are downloaded.
"""

import collections
import importlib
import math
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter9_alignment_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module(
    "chapter9_alignment_interpretability.exercises.part6_rome_memit.tests"
)
S = importlib.import_module(
    "chapter9_alignment_interpretability.exercises.part6_rome_memit.solutions"
)
utils = importlib.import_module(
    "chapter9_alignment_interpretability.exercises.part6_rome_memit.utils"
)


@pytest.fixture(scope="module")
def tiny():
    from transformer_lens import TransformerBridge, TransformerBridgeConfig
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(utils.MODEL_REPO, revision=utils.MODEL_REVISION)
    assert tokenizer is not None, "The model-editing fixture needs the GPT-2 tokenizer"
    seed = 0
    cfg = TransformerBridgeConfig(
        n_layers=3,
        d_model=32,
        d_head=8,
        n_heads=4,
        d_mlp=64,
        d_vocab=tokenizer.vocab_size,
        n_ctx=128,
        act_fn="gelu",
        normalization_type="LN",
        seed=seed,
        device="cpu",
    )
    model = TransformerBridge.boot_native(cfg, tokenizer=tokenizer)
    # Keep the original synthetic draw order and scales. Native output projections otherwise shrink by 1/sqrt(2L).
    generator = t.Generator().manual_seed(seed)
    weights = [model.W_E, model.W_pos]
    for block in model.blocks:
        attn = block.attn
        weights.extend((attn.W_Q, attn.W_O, attn.W_K, attn.W_V, block.mlp.W_in, block.mlp.W_out))
    with t.no_grad():
        for weight in [*weights, model.W_U]:
            weight.copy_(
                t.empty(weight.shape).normal_(std=cfg.initializer_range, generator=generator)
            )
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


# --------------------------------------------------------------------------------------------- wrong variants


def _min_norm_ignores_current(weight, key, desired_value):
    """Wrong: writes the desired value itself, forgetting what the key already outputs."""
    return t.outer(key, desired_value) / (key @ key)


def _min_norm_divides_by_norm(weight, key, desired_value):
    """Wrong: divides by |k| instead of |k|^2."""
    return t.outer(key, desired_value - key @ weight) / key.norm()


def _min_norm_no_zero_check(weight, key, desired_value):
    """Wrong: returns NaNs for a zero key instead of raising."""
    return t.outer(key, desired_value - key @ weight) / (key @ key)


def _precondition_multiplies(key, cov):
    """Wrong: C k instead of C^-1 k."""
    return key @ cov


def _precondition_unbatched(key, cov):
    """Wrong: treats a batch of keys (n, d) as a matrix of columns."""
    return t.linalg.solve(cov, key)


def _rome_ignores_bias(weight, key, desired_output, cov, bias=None):
    """Wrong: the residual leaves out the output bias."""
    return S.rome_update(weight, key, desired_output, cov, None)


def _rome_minimum_norm_direction(weight, key, desired_output, cov, bias=None):
    """Wrong: writes along k (the minimum-norm direction) instead of C^-1 k."""
    current = key @ weight + (0 if bias is None else bias)
    return t.outer(key, desired_output - current) / (key @ key)


def _rome_normalised_by_u(weight, key, desired_output, cov, bias=None):
    """Wrong: divides by u . u instead of u . k."""
    current = key @ weight + (0 if bias is None else bias)
    u = S.covariance_preconditioned_key(key, cov)
    return t.outer(u, desired_output - current) / (u @ u)


def _locate_off_by_one(tokenizer, prompt, subject):
    """Wrong: shifts every position by one 'for the BOS token', which the tokenizer already includes."""
    return [p + 1 for p in S.locate_subject_tokens(tokenizer, prompt, subject)]


def _locate_keeps_empty_spans(tokenizer, prompt, subject):
    """Wrong: includes empty (special-token) spans that fall inside the subject."""
    start = prompt.index(subject)
    end = start + len(subject)
    offsets = tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
    return [i for i, (s, e) in enumerate(offsets) if s < end and e > start]


def _locate_inclusive_end(tokenizer, prompt, subject):
    """Wrong: treats a token starting exactly where the subject ends as part of it."""
    start = prompt.index(subject)
    end = start + len(subject)
    offsets = tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
    return [i for i, (s, e) in enumerate(offsets) if s < e and s <= end and e > start]


def _capture_resid_post(model, tokens):
    """Wrong: the residual stream after each block, not the MLP's output."""
    names = [f"blocks.{layer}.hook_resid_post" for layer in range(model.cfg.n_layers)]
    _, cache = model.run_with_cache(tokens, names_filter=lambda name: name in names)
    return t.stack([cache[name][0] for name in names])


@t.no_grad()
def _grid_variant(
    model,
    tokens,
    subject_positions,
    target_id,
    noise,
    noise_everywhere=False,
    restore_all=False,
    clean_p_noise=False,
):
    clean = S.capture_mlp_outputs(model, tokens)
    n_samples, seq = noise.shape[0], tokens.shape[1]
    subject = t.tensor(subject_positions)
    positions = t.arange(1, seq) if noise_everywhere else subject

    def add_noise(embed, hook):
        sample = t.arange(embed.shape[0]) % n_samples
        if noise_everywhere:
            embed[:, positions] += noise[sample][:, :1]
        else:
            embed[:, positions] += noise[sample]
        return embed

    hooks = [] if clean_p_noise else [("hook_embed", add_noise)]
    p_noise = (
        model.run_with_hooks(tokens.expand(n_samples, -1), fwd_hooks=hooks)[:, -1]
        .softmax(-1)[:, target_id]
        .mean()
        .item()
    )
    rows = t.arange(seq * n_samples)
    restore_pos = rows // n_samples
    grid = t.zeros(model.cfg.n_layers, seq)
    for layer in range(model.cfg.n_layers):

        def restore(out, hook):
            if restore_all:
                out[:] = clean[hook.layer()]
            else:
                out[rows, restore_pos] = clean[hook.layer(), restore_pos]
            return out

        logits = model.run_with_hooks(
            tokens.expand(seq * n_samples, -1),
            fwd_hooks=[("hook_embed", add_noise), (f"blocks.{layer}.hook_mlp_out", restore)],
        )
        grid[layer] = logits[:, -1].softmax(-1)[:, target_id].view(seq, n_samples).mean(-1)
    return grid, p_noise


@t.no_grad()
def _cov_variant(
    model,
    layers,
    texts,
    max_tokens=128,
    batch_size=32,
    include_padding=False,
    centred=False,
    per_text=False,
):
    keys_by_layer = {layer: [] for layer in layers}
    n_texts = 0
    for b in range(0, len(texts), batch_size):
        seqs = [utils.encode(model, text)[:max_tokens] for text in texts[b : b + batch_size]]
        tokens = utils.pad_batch(seqs, model.tokenizer.eos_token_id, model.cfg.device)
        lengths = t.tensor([len(s) for s in seqs])
        real = t.arange(tokens.shape[1])[None] < lengths[:, None]
        if include_padding:
            real = t.ones_like(real)
        _, cache = model.run_with_cache(tokens)
        for layer in layers:
            keys_by_layer[layer].append(cache[f"blocks.{layer}.mlp.hook_post"][real])
        n_texts += len(seqs)
    out = []
    for layer in layers:
        keys = t.cat(keys_by_layer[layer])
        if centred:
            keys = keys - keys.mean(0)
        out.append(keys.T @ keys / (n_texts if per_text else len(keys)))
    return t.stack(out)


@t.no_grad()
def _extract_pre_keys(model, tokens, positions, layer, batch_size=512):
    """Wrong: keys before the GELU."""
    _, cache = model.run_with_cache(tokens)
    rows = t.arange(len(tokens))
    return cache[f"blocks.{layer}.mlp.hook_pre"][rows, positions], cache[
        f"blocks.{layer}.hook_mlp_out"
    ][rows, positions]


@t.no_grad()
def _extract_resid_values(model, tokens, positions, layer, batch_size=512):
    """Wrong: values from the residual stream instead of the MLP's output."""
    _, cache = model.run_with_cache(tokens)
    rows = t.arange(len(tokens))
    return cache[f"blocks.{layer}.mlp.hook_post"][rows, positions], cache[
        f"blocks.{layer}.hook_resid_post"
    ][rows, positions]


def _prefix_keys_sum(model, requests, layer, prefixes, position="subject_last"):
    """Wrong: sums over prefixes instead of averaging."""
    return S.random_prefix_keys(model, requests, layer, prefixes, position) * len(prefixes)


def _prefix_keys_last_token(model, requests, layer, prefixes, position="subject_last"):
    """Wrong: reads the key at the prompt's last token."""
    return S.random_prefix_keys(model, requests, layer, prefixes, "last")


def _value_delta_variant(
    model,
    batch,
    layer,
    reference_norm,
    *,
    steps=20,
    lr=0.5,
    kl_weight=0.0625,
    weight_decay=0.5,
    clamp_factor=4.0,
    clamp=True,
    token_sum=False,
    use_kl=True,
):
    n, n_layers = batch.n_requests, model.cfg.n_layers
    rows = t.arange(len(batch.tokens))
    kl_rows = batch.n_context + t.arange(n)
    with t.no_grad():
        _, cache = model.run_with_cache(
            batch.tokens, names_filter=[f"blocks.{layer}.hook_resid_post"]
        )
        resid_post = cache[f"blocks.{layer}.hook_resid_post"]
        base_kl = S.final_logits(
            model,
            model(resid_post, start_at_layer=layer + 1, stop_at_layer=n_layers),
            kl_rows,
            batch.kl_last,
        ).log_softmax(-1)
    owner = batch.owner[: batch.n_context]
    per_row = t.zeros(batch.n_context).index_add(
        0, batch.target_rows, t.ones(len(batch.target_rows))
    )
    per_request = t.zeros(n).index_add(0, owner, t.ones(len(owner)))
    delta = t.zeros(n, model.cfg.d_model, requires_grad=True)
    opt = t.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        resid = model(
            resid_post.index_put((rows, batch.edit_pos), delta[batch.owner], accumulate=True),
            start_at_layer=layer + 1,
            stop_at_layer=n_layers,
        )
        logp = S.final_logits(model, resid, batch.target_rows, batch.target_pos).log_softmax(-1)
        token_logp = logp.gather(-1, batch.target_ids[:, None]).squeeze(-1)
        row_logp = t.zeros(batch.n_context).index_add(0, batch.target_rows, token_logp) / (
            1 if token_sum else per_row
        )
        nll = -t.zeros(n).index_add(0, owner, row_logp) / per_request
        kl_logp = S.final_logits(model, resid, kl_rows, batch.kl_last).log_softmax(-1)
        kl = (base_kl.exp() * (base_kl - kl_logp)).sum(-1)
        loss = (
            nll
            + (kl_weight * kl if use_kl else 0)
            + weight_decay * delta.norm(dim=-1) ** 2 / reference_norm**2
        ).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if clamp:
            with t.no_grad():
                delta.mul_(
                    (clamp_factor * reference_norm / delta.norm(dim=-1)).clamp(max=1.0)[:, None]
                )
    return delta.detach(), nll.detach()


def _random_rank_one_unnormalised(shape, target_norm, *, seed=0, device="cpu"):
    """Wrong: forgets to rescale to the target norm."""
    g = t.Generator().manual_seed(seed)
    return t.outer(t.randn(shape[0], generator=g), t.randn(shape[1], generator=g)).to(device)


def _random_rank_one_unseeded(shape, target_norm, *, seed=0, device="cpu"):
    """Wrong: uses the global random state, so the seed does nothing."""
    delta = t.outer(t.randn(shape[0]), t.randn(shape[1]))
    return (delta * target_norm / delta.norm()).to(device)


@contextmanager
def _edit_without_finally(model, layer, delta):
    """Wrong: an exception inside the block leaves the edit in place."""
    W_out = model.blocks[layer].mlp.W_out
    if delta.shape != W_out.shape:
        raise ValueError("shape")
    original = W_out.data.clone()
    W_out.data += delta
    yield
    W_out.data.copy_(original)


@contextmanager
def _edit_without_shape_check(model, layer, delta):
    """Wrong: a transposed (square-broadcastable or not) delta isn't rejected up front."""
    W_out = model.blocks[layer].mlp.W_out
    original = W_out.data.clone()
    try:
        W_out.data += delta.T if delta.shape != W_out.shape else delta
        yield
    finally:
        W_out.data.copy_(original)


@t.no_grad()
def _logprobs_first_token(model, prompts, targets, fwd_hooks=()):
    """Wrong: scores only the target's first token."""
    out = []
    for prompt, target in zip(prompts, targets):
        ids = utils.encode(model, prompt)
        first = utils.target_token_ids(model, target)[0]
        out.append(model(t.tensor([ids]))[0, -1].log_softmax(-1)[first])
    return t.stack(out)


@t.no_grad()
def _logprobs_sum(model, prompts, targets, fwd_hooks=()):
    """Wrong: sums the target's token log-probs instead of averaging them."""
    lengths = t.tensor(
        [len(utils.target_token_ids(model, target)) for target in targets], dtype=t.float
    )
    return S.continuation_logprobs(model, prompts, targets, fwd_hooks) * lengths


def _efficacy_pooled(new_logp, true_logp, owner):
    """Wrong: pools all prompts, so requests with more prompts count for more."""
    return (new_logp > true_logp).float().mean().item()


def _efficacy_absolute(new_logp, true_logp, owner):
    """Wrong: success when P(new) > 0.5, instead of P(new) > P(true)."""
    return S.efficacy_scores(new_logp, t.full_like(true_logp, math.log(0.5)), owner)


def _specificity_reversed(new_logp, true_logp, owner):
    """Wrong: counts a neighbour as fine when the *new* object wins."""
    return S.efficacy_scores(new_logp, true_logp, owner)


def _entropy_variant(text, natural_log=False, unweighted=False):
    words = text.split()
    entropies = []
    for n in (2, 3):
        counts = collections.Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
        f = t.tensor(list(counts.values()), dtype=t.float64)
        f = f / f.sum()
        entropies.append(-(f * (f.log() if natural_log else f.log2())).sum().item())
    weights = (1, 1) if unweighted else (2 / 3, 4 / 3)
    return sum(w * h for w, h in zip(weights, entropies)) / sum(weights)


def _r2_tracing_alone(layer, effect, success):
    """Wrong: the second R^2 regresses on the tracing effect alone, so it can't separate layer from tracing."""
    r2_layer, _ = S.r2_gain_from_tracing(layer, effect, success)
    X = t.stack([t.ones(len(effect), dtype=t.float64), effect.double()], dim=1)
    y = success.double()
    resid = y - (X @ t.linalg.lstsq(X, y[:, None]).solution).squeeze(-1)
    return r2_layer, 1 - (resid**2).sum().item() / ((y - y.mean()) ** 2).sum().item()


def _memit_no_prior(keys, residuals, cov, lam):
    """Wrong: drops the covariance term, so nothing protects the other keys."""
    return t.linalg.lstsq(keys, residuals).solution


def _memit_identity_prior(keys, residuals, cov, lam):
    """Wrong: ridge with lam * I instead of lam * C."""
    return t.linalg.solve(
        lam * t.eye(keys.shape[1], dtype=keys.dtype) + keys.T @ keys, keys.T @ residuals
    )


def _memit_update_full_share(model, requests, layers, z, covs, prefixes, lam=15000.0):
    """Wrong: every layer tries to close the whole remaining gap instead of its share."""
    deltas = {}
    for i, layer in enumerate(layers):
        keys = S.random_prefix_keys(model, requests, layer, prefixes)
        residuals = z - S.subject_resid(model, requests, layers[-1])
        delta = S.memit_layer_delta(
            keys.double(), residuals.double(), covs[i].double(), lam
        ).float()
        model.blocks[layer].mlp.W_out.data += delta
        deltas[layer] = delta
    return deltas


def _memit_update_not_applied(model, requests, layers, z, covs, prefixes, lam=15000.0):
    """Wrong: computes every layer's update from the unedited model and never applies them."""
    deltas = {}
    for i, layer in enumerate(layers):
        keys = S.random_prefix_keys(model, requests, layer, prefixes)
        residuals = (z - S.subject_resid(model, requests, layers[-1])) / (len(layers) - i)
        deltas[layer] = S.memit_layer_delta(
            keys.double(), residuals.double(), covs[i].double(), lam
        ).float()
    return deltas


def _memit_targets_delta_only(model, requests, layer, prefixes, clamp_factor=0.75, **kwargs):
    """Wrong: returns the optimised delta instead of the target z = h + delta."""
    h = S.subject_resid(model, requests, layer)
    batch = utils.build_value_batch(model, requests, prefixes, S.locate_subject_tokens)
    delta, nll = S.optimize_value_delta(
        model, batch, layer, h.norm(dim=-1), clamp_factor=clamp_factor, **kwargs
    )
    return delta, nll


def _memit_targets_rome_clamp(model, requests, layer, prefixes, clamp_factor=0.75, **kwargs):
    """Wrong: ignores clamp_factor and keeps ROME's clamp of 4."""
    h = S.subject_resid(model, requests, layer)
    batch = utils.build_value_batch(model, requests, prefixes, S.locate_subject_tokens)
    delta, nll = S.optimize_value_delta(
        model, batch, layer, h.norm(dim=-1), clamp_factor=4.0, **kwargs
    )
    return h + delta, nll


# --------------------------------------------------------------------------------------------- cases

MODEL = object()  # placeholder for the tiny model fixture
TOKENIZER = object()

CASES = [
    (
        "test_minimum_norm_rank_one_update",
        ["minimum_norm_rank_one_update"],
        {"minimum_norm_rank_one_update": _min_norm_ignores_current},
        "ignores-current",
    ),
    (
        "test_minimum_norm_rank_one_update",
        ["minimum_norm_rank_one_update"],
        {"minimum_norm_rank_one_update": _min_norm_divides_by_norm},
        "norm-not-squared",
    ),
    (
        "test_minimum_norm_rank_one_update",
        ["minimum_norm_rank_one_update"],
        {"minimum_norm_rank_one_update": _min_norm_no_zero_check},
        "no-zero-check",
    ),
    (
        "test_covariance_preconditioned_key",
        ["covariance_preconditioned_key"],
        {"covariance_preconditioned_key": _precondition_multiplies},
        "multiplies",
    ),
    (
        "test_covariance_preconditioned_key",
        ["covariance_preconditioned_key"],
        {"covariance_preconditioned_key": _precondition_unbatched},
        "unbatched",
    ),
    ("test_rome_update", ["rome_update"], {"rome_update": _rome_ignores_bias}, "ignores-bias"),
    (
        "test_rome_update",
        ["rome_update"],
        {"rome_update": _rome_minimum_norm_direction},
        "min-norm-direction",
    ),
    (
        "test_rome_update",
        ["rome_update"],
        {"rome_update": _rome_normalised_by_u},
        "normalised-by-u",
    ),
    (
        "test_locate_subject_tokens",
        ["locate_subject_tokens", TOKENIZER],
        {"locate_subject_tokens": _locate_off_by_one},
        "off-by-one",
    ),
    (
        "test_locate_subject_tokens",
        ["locate_subject_tokens", TOKENIZER],
        {"locate_subject_tokens": _locate_keeps_empty_spans},
        "empty-spans",
    ),
    (
        "test_locate_subject_tokens",
        ["locate_subject_tokens", TOKENIZER],
        {"locate_subject_tokens": _locate_inclusive_end},
        "inclusive-end",
    ),
    (
        "test_capture_mlp_outputs",
        ["capture_mlp_outputs", MODEL],
        {"capture_mlp_outputs": _capture_resid_post},
        "resid-post",
    ),
    (
        "test_activation_patching_mlp_grid",
        ["activation_patching_mlp_grid", MODEL],
        {"activation_patching_mlp_grid": lambda *a: _grid_variant(*a, noise_everywhere=True)},
        "noise-everywhere",
    ),
    (
        "test_activation_patching_mlp_grid",
        ["activation_patching_mlp_grid", MODEL],
        {"activation_patching_mlp_grid": lambda *a: _grid_variant(*a, restore_all=True)},
        "restore-all-positions",
    ),
    (
        "test_activation_patching_mlp_grid",
        ["activation_patching_mlp_grid", MODEL],
        {"activation_patching_mlp_grid": lambda *a: _grid_variant(*a, clean_p_noise=True)},
        "clean-baseline",
    ),
    (
        "test_estimate_key_covariance",
        ["estimate_key_covariance", MODEL],
        {"estimate_key_covariance": lambda *a, **k: _cov_variant(*a, **k, include_padding=True)},
        "includes-padding",
    ),
    (
        "test_estimate_key_covariance",
        ["estimate_key_covariance", MODEL],
        {"estimate_key_covariance": lambda *a, **k: _cov_variant(*a, **k, centred=True)},
        "centred",
    ),
    (
        "test_estimate_key_covariance",
        ["estimate_key_covariance", MODEL],
        {"estimate_key_covariance": lambda *a, **k: _cov_variant(*a, **k, per_text=True)},
        "per-text",
    ),
    (
        "test_extract_mlp_keys_and_values",
        ["extract_mlp_keys_and_values", MODEL],
        {"extract_mlp_keys_and_values": _extract_pre_keys},
        "pre-gelu",
    ),
    (
        "test_extract_mlp_keys_and_values",
        ["extract_mlp_keys_and_values", MODEL],
        {"extract_mlp_keys_and_values": _extract_resid_values},
        "resid-values",
    ),
    (
        "test_random_prefix_keys",
        ["random_prefix_keys", MODEL, "locate_subject_tokens", "Request"],
        {"random_prefix_keys": _prefix_keys_sum},
        "sum",
    ),
    (
        "test_random_prefix_keys",
        ["random_prefix_keys", MODEL, "locate_subject_tokens", "Request"],
        {"random_prefix_keys": _prefix_keys_last_token},
        "last-token",
    ),
    (
        "test_optimize_value_delta",
        ["optimize_value_delta", MODEL, "build_value_batch", "locate_subject_tokens", "Request"],
        {"optimize_value_delta": lambda *a, **k: _value_delta_variant(*a, **k, clamp=False)},
        "no-clamp",
    ),
    (
        "test_optimize_value_delta",
        ["optimize_value_delta", MODEL, "build_value_batch", "locate_subject_tokens", "Request"],
        {"optimize_value_delta": lambda *a, **k: _value_delta_variant(*a, **k, token_sum=True)},
        "token-sum",
    ),
    (
        "test_optimize_value_delta",
        ["optimize_value_delta", MODEL, "build_value_batch", "locate_subject_tokens", "Request"],
        {"optimize_value_delta": lambda *a, **k: _value_delta_variant(*a, **k, use_kl=False)},
        "no-kl",
    ),
    (
        "test_make_same_norm_random_rank_one",
        ["make_same_norm_random_rank_one"],
        {"make_same_norm_random_rank_one": _random_rank_one_unnormalised},
        "unnormalised",
    ),
    (
        "test_make_same_norm_random_rank_one",
        ["make_same_norm_random_rank_one"],
        {"make_same_norm_random_rank_one": _random_rank_one_unseeded},
        "unseeded",
    ),
    (
        "test_temporary_mlp_weight_edit",
        ["temporary_mlp_weight_edit"],
        {"temporary_mlp_weight_edit": _edit_without_finally},
        "no-finally",
    ),
    (
        "test_temporary_mlp_weight_edit",
        ["temporary_mlp_weight_edit"],
        {"temporary_mlp_weight_edit": _edit_without_shape_check},
        "no-shape-check",
    ),
    (
        "test_continuation_logprobs",
        ["continuation_logprobs", MODEL],
        {"continuation_logprobs": _logprobs_first_token},
        "first-token",
    ),
    (
        "test_continuation_logprobs",
        ["continuation_logprobs", MODEL],
        {"continuation_logprobs": _logprobs_sum},
        "sum",
    ),
    ("test_efficacy_scores", ["efficacy_scores"], {"efficacy_scores": _efficacy_pooled}, "pooled"),
    (
        "test_efficacy_scores",
        ["efficacy_scores"],
        {"efficacy_scores": _efficacy_absolute},
        "absolute",
    ),
    (
        "test_neighbourhood_specificity",
        ["neighbourhood_specificity"],
        {"neighbourhood_specificity": _specificity_reversed},
        "reversed",
    ),
    (
        "test_ngram_entropy",
        ["ngram_entropy"],
        {"ngram_entropy": lambda text: _entropy_variant(text, natural_log=True)},
        "natural-log",
    ),
    (
        "test_ngram_entropy",
        ["ngram_entropy"],
        {"ngram_entropy": lambda text: _entropy_variant(text, unweighted=True)},
        "unweighted",
    ),
    (
        "test_r2_gain_from_tracing",
        ["r2_gain_from_tracing"],
        {"r2_gain_from_tracing": _r2_tracing_alone},
        "tracing-alone",
    ),
    (
        "test_memit_layer_delta",
        ["memit_layer_delta"],
        {"memit_layer_delta": _memit_no_prior},
        "no-prior",
    ),
    (
        "test_memit_layer_delta",
        ["memit_layer_delta"],
        {"memit_layer_delta": _memit_identity_prior},
        "identity-prior",
    ),
    (
        "test_memit_targets",
        ["memit_targets", MODEL, "Request", "subject_resid"],
        {"memit_targets": _memit_targets_delta_only},
        "delta-only",
    ),
    (
        "test_memit_targets",
        ["memit_targets", MODEL, "Request", "subject_resid"],
        {"memit_targets": _memit_targets_rome_clamp},
        "rome-clamp",
    ),
    (
        "test_memit_update",
        [
            "memit_update",
            MODEL,
            "Request",
            "subject_resid",
            "random_prefix_keys",
            "memit_layer_delta",
        ],
        {"memit_update": _memit_update_full_share},
        "full-share",
    ),
    (
        "test_memit_update",
        [
            "memit_update",
            MODEL,
            "Request",
            "subject_resid",
            "random_prefix_keys",
            "memit_layer_delta",
        ],
        {"memit_update": _memit_update_not_applied},
        "not-applied",
    ),
]


def _arguments(names, replaced, model):
    out = []
    for name in names:
        if name is MODEL:
            out.append(model)
        elif name is TOKENIZER:
            out.append(model.tokenizer)
        elif name in ("Request", "build_value_batch"):
            out.append(getattr(utils, name))
        else:
            out.append(replaced.get(name, getattr(S, name)))
    return out


def _key(case):
    return (
        case[0],
        tuple(
            n if isinstance(n, str) else ("model" if n is MODEL else "tokenizer") for n in case[1]
        ),
    )


SOLUTION_CASES = {}
for case in CASES:
    SOLUTION_CASES.setdefault(_key(case), case)


@pytest.mark.parametrize(
    "case", list(SOLUTION_CASES.values()), ids=[c[0][5:] for c in SOLUTION_CASES.values()]
)
def test_solution_passes(case, tiny):
    getattr(tests, case[0])(*_arguments(case[1], {}, tiny))


@pytest.mark.parametrize("case", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(case, tiny):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError, TypeError)):
        getattr(tests, case[0])(*_arguments(case[1], case[2], tiny))
