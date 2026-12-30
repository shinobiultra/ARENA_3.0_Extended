# %%


import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation
import torch as t
from IPython.display import display
from jaxtyping import Float
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")
t.set_float32_matmul_precision("high")  # TF32 matmuls on recent NVIDIA GPUs: much faster, accurate enough here

# Make sure exercises are in the path
chapter = "chapter9_alignment_interpretability"
section = "part6_rome_memit"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part6_rome_memit.tests as tests
import part6_rome_memit.utils as utils
from part6_rome_memit.utils import LOUVRE, Request

MAIN = __name__ == "__main__"

# %%

if MAIN:
    model = utils.load_gpt2_medium(device)
    print(model.cfg.n_layers, model.cfg.d_model, model.cfg.d_mlp)

# %%

TOY = utils.toy_memory(seed=0)  # 2-D keys from an elongated cloud, a 2x2 W, and one key k* we want to rewrite

if MAIN:
    utils.plot_toy_memory(TOY)

# %%

def minimum_norm_rank_one_update(
    weight: Float[Tensor, "d_in d_out"], key: Float[Tensor, "d_in"], desired_value: Float[Tensor, "d_out"]
) -> Float[Tensor, "d_in d_out"]:
    """The smallest (Frobenius) update delta with key @ (weight + delta) == desired_value."""
    if key.norm() == 0:
        raise ValueError("The key must be nonzero: no update can change a zero key's output")
    residual = desired_value - key @ weight
    return t.outer(key, residual) / (key @ key)


if MAIN:
    tests.test_minimum_norm_rank_one_update(minimum_norm_rank_one_update)

# %%

def covariance_preconditioned_key(
    key: Float[Tensor, "*batch d"], cov: Float[Tensor, "d d"]
) -> Float[Tensor, "*batch d"]:
    """C^{-1} k for one key (d,) or each row of a batch of keys (n, d)."""
    if key.ndim == 1:
        return t.linalg.solve(cov, key)
    return t.linalg.solve(cov, key.T).T  # the keys as the columns of one right-hand side


if MAIN:
    tests.test_covariance_preconditioned_key(covariance_preconditioned_key)

# %%

def rome_update(
    weight: Float[Tensor, "d_in d_out"],
    key: Float[Tensor, "d_in"],
    desired_output: Float[Tensor, "d_out"],
    cov: Float[Tensor, "d_in d_in"],
    bias: Float[Tensor, "d_out"] | None = None,
) -> Float[Tensor, "d_in d_out"]:
    """The update delta that minimises tr(delta^T C delta) subject to key @ (weight + delta) + bias == desired_output."""
    current_output = key @ weight + (0 if bias is None else bias)
    u = covariance_preconditioned_key(key, cov)
    return t.outer(u, desired_output - current_output) / (u @ key)


if MAIN:
    tests.test_rome_update(rome_update)

# %%

if MAIN:
    toy_cov = TOY.keys.T @ TOY.keys / len(TOY.keys)
    toy_edits = {
        "minimum-norm write": minimum_norm_rank_one_update(TOY.W, TOY.k_star, TOY.v_star),
        "covariance-aware write": rome_update(TOY.W, TOY.k_star, TOY.v_star, toy_cov),
    }
    for name, delta in toy_edits.items():
        moved = (TOY.keys @ delta).norm(dim=-1)
        print(f"{name:24}: k* -> {(TOY.k_star @ (TOY.W + delta)).tolist()}, other keys moved {moved.mean():.3f} on average")
    utils.plot_toy_memory(TOY, toy_edits)

# %%

@t.no_grad()
def is_known(model, requests: list[Request]) -> list[bool]:
    """Is the true object's first token GPT-2's top prediction after each rewrite prompt?"""
    seqs = [utils.encode(model, r.text) for r in requests]
    logits = model(utils.pad_batch(seqs, model.tokenizer.eos_token_id, device))
    top = logits[t.arange(len(seqs)), t.tensor([len(s) - 1 for s in seqs])].argmax(-1)
    return [top[i].item() == utils.target_token_ids(model, r.target_true)[0] for i, r in enumerate(requests)]


if MAIN:
    counterfact = utils.load_counterfact()
    cases = utils.shuffled_cases(counterfact, seed=0)
    known = [r for b in range(0, 2000, 200) for r, k in zip(cases[b : b + 200], is_known(model, cases[b : b + 200])) if k]
    known_facts = known[:50]
    print(f"{len(known)} of the first 2000 cases are known; we trace the first 50, e.g.")
    for r in known_facts[:5]:
        print(f"  {r.text!r} -> {r.target_true!r}   (CounterFact's new object: {r.target_new!r})")

# %%

def locate_subject_tokens(tokenizer, prompt: str, subject: str) -> list[int]:
    """Positions (in the tokenised prompt, BOS included) of every token that overlaps the first occurrence of subject."""
    start = prompt.index(subject)
    end = start + len(subject)
    offsets = tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
    return [i for i, (s, e) in enumerate(offsets) if s < e and s < end and e > start]


if MAIN:
    tests.test_locate_subject_tokens(locate_subject_tokens, model.tokenizer)

if MAIN:
    for r in known_facts[:3]:
        positions = locate_subject_tokens(model.tokenizer, r.text, r.subject)
        tokens = model.to_tokens(r.text)[0]
        print(r.subject, "->", positions, [model.to_string(tokens[p]) for p in positions])

# %%

def capture_mlp_outputs(model, tokens: Float[Tensor, "1 seq"]) -> Float[Tensor, "n_layers seq d_model"]:
    """The clean output of every layer's MLP (blocks.{l}.hook_mlp_out), for a batch containing one prompt."""
    names = [f"blocks.{layer}.hook_mlp_out" for layer in range(model.cfg.n_layers)]
    _, cache = model.run_with_cache(tokens, names_filter=lambda name: name in names)
    return t.stack([cache[name][0] for name in names])


if MAIN:
    tests.test_capture_mlp_outputs(capture_mlp_outputs, model)

# %%

@t.no_grad()
def activation_patching_mlp_grid(
    model,
    tokens: Float[Tensor, "1 seq"],
    subject_positions: list[int],
    target_id: int,
    noise: Float[Tensor, "n_samples n_subject d_model"],
) -> tuple[Float[Tensor, "n_layers seq"], float]:
    """P(target) when restoring the clean MLP output at each (layer, position) in subject-noised runs; and P with no
    restoration. Both are averaged over the noise samples."""
    clean = capture_mlp_outputs(model, tokens)  # [n_layers, seq, d_model]
    n_samples, seq = noise.shape[0], tokens.shape[1]
    subject = t.tensor(subject_positions, device=tokens.device)

    def add_noise(embed, hook):
        sample = t.arange(embed.shape[0], device=embed.device) % n_samples
        embed[:, subject] += noise[sample]
        return embed

    noised = model.run_with_hooks(tokens.expand(n_samples, -1), fwd_hooks=[("hook_embed", add_noise)])
    p_noise = noised[:, -1].softmax(-1)[:, target_id].mean().item()

    rows = t.arange(seq * n_samples, device=tokens.device)
    restore_pos = rows // n_samples
    grid = t.zeros(model.cfg.n_layers, seq)
    for layer in range(model.cfg.n_layers):

        def restore(mlp_out, hook):
            mlp_out[rows, restore_pos] = clean[hook.layer(), restore_pos]
            return mlp_out

        logits = model.run_with_hooks(
            tokens.expand(seq * n_samples, -1),
            fwd_hooks=[("hook_embed", add_noise), (f"blocks.{layer}.hook_mlp_out", restore)],
        )
        probs = logits[:, -1].softmax(-1)[:, target_id]
        grid[layer] = probs.view(seq, n_samples).mean(-1).cpu()
    return grid, p_noise


if MAIN:
    tests.test_activation_patching_mlp_grid(activation_patching_mlp_grid, model)

# %%

def trace_fact(model, request: Request, noise_scale: float, n_samples: int = 10, seed: int = 0) -> dict:
    """Causal-trace one known fact: clean P, noised P, and the restoration grid."""
    tokens = model.to_tokens(request.text)
    subject_positions = locate_subject_tokens(model.tokenizer, request.text, request.subject)
    target_id = utils.target_token_ids(model, request.target_true)[0]
    generator = t.Generator(device=tokens.device).manual_seed(seed)
    noise = noise_scale * t.randn(n_samples, len(subject_positions), model.cfg.d_model, device=tokens.device,
                                  generator=generator)
    grid, p_noise = activation_patching_mlp_grid(model, tokens, subject_positions, target_id, noise)
    with t.no_grad():
        p_clean = model(tokens)[0, -1].softmax(-1)[target_id].item()
    return dict(grid=grid, p_noise=p_noise, p_clean=p_clean, subject_positions=subject_positions,
                n_tokens=tokens.shape[1], tokens=tokens[0])


if MAIN:
    subject_embeddings = t.cat(
        [model.W_E[model.to_tokens(r.text)[0, locate_subject_tokens(model.tokenizer, r.text, r.subject)]] for r in known_facts]
    )
    NOISE_SCALE = 3 * subject_embeddings.std().item()
    print(f"noise scale: {NOISE_SCALE:.3f}")
    example = trace_fact(model, known_facts[0], NOISE_SCALE)
    labels = [model.to_string(tok) + ("*" if i in example["subject_positions"] else "") for i, tok in enumerate(example["tokens"])]
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow((example["grid"] - example["p_noise"]).T[1:].numpy(), aspect="auto", cmap="Purples", vmin=0)
    ax.set(yticks=range(len(labels) - 1), xlabel="layer whose MLP output is restored",
           title=f"{known_facts[0].text!r} -> {known_facts[0].target_true!r}: P clean {example['p_clean']:.2f}, "
           f"noised {example['p_noise']:.2f}")
    ax.set_yticklabels(labels[1:])
    plt.colorbar(im, label="indirect effect")
    plt.show()

# %%

def grouped_effect(trace: dict) -> Float[Tensor, "n_groups n_layers"]:
    """Mean indirect effect in each of Meng et al.'s position groups (NaN where a prompt has no token in a group)."""
    effect = trace["grid"] - trace["p_noise"]
    groups = utils.position_groups(trace["n_tokens"], trace["subject_positions"])
    return t.stack([effect[:, g].mean(-1) if g else t.full((effect.shape[0],), float("nan")) for g in groups])


if MAIN:
    traces = [trace_fact(model, r, NOISE_SCALE) for r in tqdm(known_facts, desc="tracing")]
    tracing_effects = t.stack([grouped_effect(tr) for tr in traces])  # [n_facts, n_groups, n_layers]
    mean_tracing_effect = tracing_effects.nanmean(0)
    last_subject_effect = tracing_effects[:, 2]  # [n_facts, n_layers]: the row ROME uses
    TRACING_PEAK = int(last_subject_effect.mean(0).argmax())
    p_clean = np.mean([tr["p_clean"] for tr in traces])
    p_noise = np.mean([tr["p_noise"] for tr in traces])
    print(f"mean P(true object): clean {p_clean:.3f}, noised {p_noise:.3f}")
    print(f"largest mean effect at the last subject token: layer {TRACING_PEAK} ({last_subject_effect.mean(0).max():.3f})")
    print(f"largest mean effect at the last token: layer {mean_tracing_effect[5].argmax()} ({mean_tracing_effect[5].max():.3f})")
    fig, ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
    utils.plot_trace_heatmap(ax, mean_tracing_effect, f"restoring one MLP output, mean over {len(traces)} known facts",
                             peak=TRACING_PEAK)
    plt.show()

# %%

ROME_LAYER = 8

# %%

@t.no_grad()
def estimate_key_covariance(
    model, layers: list[int], texts: list[str], max_tokens: int = 128, batch_size: int = 32
) -> Float[Tensor, "n_layers d_mlp d_mlp"]:
    """Uncentred second moment of the MLP keys (blocks.{l}.mlp.hook_post) at each layer, over all real tokens."""
    d = model.cfg.d_mlp
    cov = t.zeros(len(layers), d, d, device=model.cfg.device)
    n_tokens = 0
    names = [f"blocks.{layer}.mlp.hook_post" for layer in layers]
    for b in range(0, len(texts), batch_size):
        seqs = [utils.encode(model, text)[:max_tokens] for text in texts[b : b + batch_size]]
        tokens = utils.pad_batch(seqs, model.tokenizer.eos_token_id, model.cfg.device)
        lengths = t.tensor([len(s) for s in seqs], device=model.cfg.device)
        real = t.arange(tokens.shape[1], device=tokens.device)[None] < lengths[:, None]
        _, cache = model.run_with_cache(tokens, names_filter=lambda name: name in names, stop_at_layer=max(layers) + 1)
        for i, name in enumerate(names):
            keys = cache[name][real]  # [n_real_tokens, d_mlp]
            cov[i] += keys.T @ keys
        n_tokens += int(real.sum())
    return cov / n_tokens


if MAIN:
    tests.test_estimate_key_covariance(estimate_key_covariance, model)

# %%

if MAIN:
    wikitext = utils.wikitext_contexts(20_000, seed=0)
    start = time.time()
    key_covariance = estimate_key_covariance(model, list(range(model.cfg.n_layers)), wikitext)
    n_wiki_tokens = sum(min(len(utils.encode(model, text)), 128) for text in wikitext)
    print(f"24 covariance matrices from {len(wikitext)} paragraphs ({n_wiki_tokens} tokens) in {time.time() - start:.0f}s")
    eigenvalues = t.linalg.eigvalsh(key_covariance[ROME_LAYER].double())
    print(f"layer {ROME_LAYER}: eigenvalues from {eigenvalues[0]:.2e} to {eigenvalues[-1]:.2e}; the top one is "
          f"{eigenvalues[-1] / eigenvalues.sum():.0%} of the trace")

# %%

@t.no_grad()
def extract_mlp_keys_and_values(
    model, tokens: Tensor, positions: Tensor, layer: int, batch_size: int = 512
) -> tuple[Float[Tensor, "batch d_mlp"], Float[Tensor, "batch d_model"]]:
    """The MLP key and output at (row, positions[row]) for every row of tokens, at one layer."""
    names = [f"blocks.{layer}.mlp.hook_post", f"blocks.{layer}.hook_mlp_out"]
    keys, values = [], []
    for b in range(0, len(tokens), batch_size):
        chunk = tokens[b : b + batch_size]
        _, cache = model.run_with_cache(chunk, names_filter=lambda name: name in names, stop_at_layer=layer + 1)
        rows = t.arange(len(chunk), device=tokens.device)
        keys.append(cache[names[0]][rows, positions[b : b + batch_size]])
        values.append(cache[names[1]][rows, positions[b : b + batch_size]])
    return t.cat(keys), t.cat(values)


if MAIN:
    tests.test_extract_mlp_keys_and_values(extract_mlp_keys_and_values, model)

# %%

if MAIN:
    prefixes = utils.make_prefixes(model, n_per_start=1, length=10, seed=0)
    for prefix in prefixes:
        print(repr(prefix + LOUVRE.text))

# %%

def random_prefix_keys(
    model, requests: list[Request], layer: int, prefixes: list[str], position: str = "subject_last"
) -> Float[Tensor, "n_requests d_mlp"]:
    """Each request's key at `layer`, averaged over its prompt behind each prefix."""
    tokens, positions, owner = utils.key_batch(model, requests, prefixes, locate_subject_tokens, position)
    keys, _ = extract_mlp_keys_and_values(model, tokens, positions, layer)
    summed = t.zeros(len(requests), model.cfg.d_mlp, device=keys.device).index_add(0, owner, keys)
    return summed / len(prefixes)


if MAIN:
    tests.test_random_prefix_keys(random_prefix_keys, model, locate_subject_tokens, Request)

# %%

def final_logits(model, resid: Tensor, rows: Tensor, positions: Tensor) -> Tensor:
    """Logits at (rows[i], positions[i]) of a final residual stream, without unembedding the rest of the batch."""
    return model.unembed(model.ln_final(resid[rows, positions][:, None]))[:, 0]


def optimize_value_delta(
    model,
    batch: utils.ValueBatch,
    layer: int,
    reference_norm: Float[Tensor, "n_requests"],
    *,
    steps: int = 20,
    lr: float = 0.5,
    kl_weight: float = 0.0625,
    weight_decay: float = 0.5,
    clamp_factor: float = 4.0,
) -> tuple[Float[Tensor, "n_requests d_model"], Float[Tensor, "n_requests"]]:
    """ROME's value optimisation for every request in the batch. `reference_norm` is |v_0| for each request (it scales the
    weight decay and the clamp). Returns (delta, NLL per request at the last step)."""
    n, n_layers = batch.n_requests, model.cfg.n_layers
    dev = batch.tokens.device
    rows = t.arange(len(batch.tokens), device=dev)
    kl_rows = batch.n_context + t.arange(n, device=dev)
    name = f"blocks.{layer}.hook_resid_post"
    with t.no_grad():
        _, cache = model.run_with_cache(batch.tokens, names_filter=[name], stop_at_layer=layer + 1)
        resid_post = cache[name]
        clean = model(resid_post, start_at_layer=layer + 1, stop_at_layer=n_layers)
        base_kl = final_logits(model, clean, kl_rows, batch.kl_last).log_softmax(-1)
    context_owner = batch.owner[: batch.n_context]
    ones = t.ones(len(batch.target_rows), device=dev)
    tokens_per_row = t.zeros(batch.n_context, device=dev).index_add(0, batch.target_rows, ones)
    rows_per_request = t.zeros(n, device=dev).index_add(0, context_owner, t.ones(batch.n_context, device=dev))

    delta = t.zeros(n, model.cfg.d_model, device=dev, requires_grad=True)
    opt = t.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        edited = resid_post.index_put((rows, batch.edit_pos), delta[batch.owner], accumulate=True)
        resid = model(edited, start_at_layer=layer + 1, stop_at_layer=n_layers)
        # NLL of the new object: mean over each row's target tokens, then over each request's rows
        logp = final_logits(model, resid, batch.target_rows, batch.target_pos).log_softmax(-1)
        token_logp = logp.gather(-1, batch.target_ids[:, None]).squeeze(-1)
        row_logp = t.zeros(batch.n_context, device=dev).index_add(0, batch.target_rows, token_logp) / tokens_per_row
        nll = -t.zeros(n, device=dev).index_add(0, context_owner, row_logp) / rows_per_request
        # KL on "{subject} is a", and weight decay
        kl_logp = final_logits(model, resid, kl_rows, batch.kl_last).log_softmax(-1)
        kl = (base_kl.exp() * (base_kl - kl_logp)).sum(-1)
        decay = weight_decay * delta.norm(dim=-1) ** 2 / reference_norm**2
        loss = (nll + kl_weight * kl + decay).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with t.no_grad():  # clip each request's delta to norm clamp_factor * |v_0|
            scale = (clamp_factor * reference_norm / delta.norm(dim=-1).clamp_min(1e-12)).clamp(max=1.0)
            delta.mul_(scale[:, None])
    return delta.detach(), nll.detach()


if MAIN:
    tests.test_optimize_value_delta(optimize_value_delta, model, utils.build_value_batch, locate_subject_tokens, Request)

# %%

def make_same_norm_random_rank_one(
    shape: tuple[int, int], target_norm: float, *, seed: int = 0, device: t.device | str = "cpu"
) -> Float[Tensor, "d_in d_out"]:
    """A seeded random rank-one matrix with Frobenius norm target_norm."""
    generator = t.Generator().manual_seed(seed)
    u = t.randn(shape[0], generator=generator)
    v = t.randn(shape[1], generator=generator)
    delta = t.outer(u, v)
    return (delta * (target_norm / delta.norm())).to(device)


@contextmanager
def temporary_mlp_weight_edit(model, layer: int, delta: Float[Tensor, "d_mlp d_model"]) -> Iterator[None]:
    """Add delta to blocks[layer].mlp.W_out inside the with-block; always restore the original weights."""
    W_out = model.blocks[layer].mlp.W_out
    if delta.shape != W_out.shape:
        raise ValueError(f"delta has shape {tuple(delta.shape)}, but W_out has shape {tuple(W_out.shape)}")
    original = W_out.data.clone()
    W_out.data += delta.to(W_out.device, W_out.dtype)
    try:
        yield
    finally:
        W_out.data.copy_(original)


if MAIN:
    tests.test_make_same_norm_random_rank_one(make_same_norm_random_rank_one)
    tests.test_temporary_mlp_weight_edit(temporary_mlp_weight_edit)

# %%

ROW_LAYER_BUDGET = 1200  # batch rows x layers run above the edit: bounds the value optimisation's activation memory


def edit_chunk(model, layer: int, n_prefixes: int) -> int:
    """How many requests to optimise at once: the backward pass stores activations for every row and every later layer."""
    layers_above = max(model.cfg.n_layers - layer - 1, 1)
    return max(1, min(64, ROW_LAYER_BUDGET // ((n_prefixes + 1) * layers_above)))


def subject_keys_and_values(model, requests: list[Request], layer: int, position: str = "subject_last"):
    """Key and MLP output at the edit position of each request's own (unprefixed) prompt."""
    tokens, positions, _ = utils.key_batch(model, requests, [""], locate_subject_tokens, position)
    return extract_mlp_keys_and_values(model, tokens, positions, layer)


def rome_values(model, requests: list[Request], layer: int, prefixes: list[str], position: str = "subject_last",
                **kwargs) -> tuple[Tensor, Tensor, Tensor]:
    """Steps 2 and 3 for many requests at once: each one's prefix-averaged key k*, its value v* = v_0 + delta, and the
    final NLL of the new object."""
    keys, values, nlls = [], [], []
    size = edit_chunk(model, layer, len(prefixes))
    for c in range(0, len(requests), size):
        chunk = requests[c : c + size]
        keys.append(random_prefix_keys(model, chunk, layer, prefixes, position))
        _, v0 = subject_keys_and_values(model, chunk, layer, position)
        batch = utils.build_value_batch(model, chunk, prefixes, locate_subject_tokens, position)
        delta, nll = optimize_value_delta(model, batch, layer, v0.norm(dim=-1), **kwargs)
        values.append(v0 + delta)
        nlls.append(nll)
    return t.cat(keys), t.cat(values), t.cat(nlls)


def rome_factors_from(model, layer: int, keys: Tensor, values: Tensor, cov: Tensor) -> tuple[Tensor, Tensor]:
    """Step 4 in factored form: rome_update(W_out, keys[i], values[i], cov, b_out) == outer(u[i], r[i])."""
    mlp = model.blocks[layer].mlp
    u = covariance_preconditioned_key(keys, cov)
    r = (values - (keys @ mlp.W_out.data + mlp.b_out.data)) / (u * keys).sum(-1, keepdim=True)
    return u, r


def rome_edit(model, request: Request, layer: int, prefixes: list[str], cov: Tensor, position: str = "subject_last",
              **kwargs) -> Float[Tensor, "d_mlp d_model"]:
    """ROME's update to blocks[layer].mlp.W_out for one request."""
    keys, values, _ = rome_values(model, [request], layer, prefixes, position, **kwargs)
    mlp = model.blocks[layer].mlp
    return rome_update(mlp.W_out.data, keys[0], values[0], cov, mlp.b_out.data)


def rome_factors(model, requests: list[Request], layer: int, prefixes: list[str], cov: Tensor,
                 position: str = "subject_last", **kwargs) -> tuple[Tensor, Tensor, Tensor]:
    """Independent ROME edits for many requests: update i is outer(u[i], r[i]). Also returns each value's final NLL."""
    keys, values, nll = rome_values(model, requests, layer, prefixes, position, **kwargs)
    return (*rome_factors_from(model, layer, keys, values, cov), nll)

# %%

@t.no_grad()
def continuation_logprobs(model, prompts: list[str], targets: list[str], fwd_hooks=()) -> Float[Tensor, "n"]:
    """Mean log-prob of each target's tokens after its prompt."""
    seqs, spans = [], []
    for prompt, target in zip(prompts, targets):
        prompt_ids, target_ids = utils.encode(model, prompt), utils.target_token_ids(model, target)
        seqs.append(prompt_ids + target_ids)
        spans.append((len(prompt_ids), target_ids))
    tokens = utils.pad_batch(seqs, model.tokenizer.eos_token_id, model.cfg.device)
    logp = model.run_with_hooks(tokens, fwd_hooks=list(fwd_hooks)).log_softmax(-1)
    out = []
    for i, (n_prompt, target_ids) in enumerate(spans):
        ids = t.tensor(target_ids, device=logp.device)
        out.append(logp[i, n_prompt - 1 : n_prompt - 1 + len(ids)].gather(-1, ids[:, None]).mean())
    return t.stack(out)


def efficacy_scores(new_logp: Tensor, true_logp: Tensor, owner: Tensor) -> float:
    """Mean over requests of the fraction of each request's prompts where the new object beats the true one."""
    success = (new_logp > true_logp).float().cpu()
    owner = owner.cpu()
    n = int(owner.max()) + 1
    per_request = t.zeros(n).index_add(0, owner, success) / t.zeros(n).index_add(0, owner, t.ones(len(owner)))
    return per_request.mean().item()


if MAIN:
    tests.test_continuation_logprobs(continuation_logprobs, model)
    tests.test_efficacy_scores(efficacy_scores)

# %%

@t.no_grad()
def request_logprobs(model, requests: list[Request], kind: str, edits=None, batch_size: int = 128):
    """log P(new) and log P(true) on every prompt of one kind ("rewrite", "paraphrase", "neighbour"), and each prompt's
    request. With edits = (layer, u, r), request i is scored under the edit outer(u[i], r[i])."""
    prompts, targets, owner = [], [], []
    for i, req in enumerate(requests):
        for prompt in {"rewrite": [req.text], "paraphrase": req.paraphrases, "neighbour": req.neighbours}[kind]:
            prompts += [prompt, prompt]
            targets += [req.target_new, req.target_true]
            owner += [i, i]
    out = []
    for b in range(0, len(prompts), batch_size):
        hooks = []
        if edits is not None:
            layer, u, r = edits
            hooks = utils.rank_one_hooks(layer, u, r, t.tensor(owner[b : b + batch_size], device=u.device))
        out.append(continuation_logprobs(model, prompts[b : b + batch_size], targets[b : b + batch_size], hooks))
    logp = t.cat(out).view(-1, 2).cpu()
    return logp[:, 0], logp[:, 1], t.tensor(owner[::2])

# %%

if MAIN:
    torch_seed = t.manual_seed(0)
    louvre_delta = rome_edit(model, LOUVRE, ROME_LAYER, prefixes, key_covariance[ROME_LAYER])
    W_out = model.blocks[ROME_LAYER].mlp.W_out
    louvre_rel_norm = (louvre_delta.norm() / W_out.norm()).item()
    print(f"|delta W| / |W_out| = {louvre_rel_norm:.4f}, rank {t.linalg.matrix_rank(louvre_delta).item()}")

    show = [LOUVRE.text, *LOUVRE.paraphrases[:4], LOUVRE.neighbours[0], LOUVRE.neighbours[1], "The Colosseum is in the city of"]
    rows = []
    for edited in [False, True]:
        with temporary_mlp_weight_edit(model, ROME_LAYER, louvre_delta if edited else t.zeros_like(W_out)):
            for target in ["Paris", "Rome"]:
                rows.append(continuation_logprobs(model, show, [target] * len(show)).exp().cpu())
    louvre_table = pd.DataFrame(
        {"P(Paris) before": rows[0], "P(Rome) before": rows[1], "P(Paris) after": rows[2], "P(Rome) after": rows[3]},
        index=show,
    )
    display(louvre_table.style.format("{:.3f}").background_gradient(cmap="Purples", vmin=0, vmax=1))

    with temporary_mlp_weight_edit(model, ROME_LAYER, louvre_delta):
        new, true, owner = request_logprobs(model, [LOUVRE], "paraphrase")
        louvre_paraphrase = efficacy_scores(new, true, owner)
        new, true, owner = request_logprobs(model, [LOUVRE], "neighbour")
        louvre_neighbours = efficacy_scores(true, new, owner)
        louvre_text = utils.generate(model, ["The Louvre is"], n_tokens=40, seed=0)[0]
    print(f"Rome beats Paris on {louvre_paraphrase:.0%} of the 20 held-out paraphrases; Paris still beats Rome on "
          f"{louvre_neighbours:.0%} of the 10 Paris landmarks.")
    print("Edited model:", repr(louvre_text))

# %%

def neighbourhood_specificity(new_logp: Tensor, true_logp: Tensor, owner: Tensor) -> float:
    """Mean over requests of the fraction of neighbourhood prompts where the true object still beats the new one."""
    return efficacy_scores(true_logp, new_logp, owner)


if MAIN:
    tests.test_neighbourhood_specificity(neighbourhood_specificity)

# %%

def ngram_entropy(text: str, ns: tuple[int, ...] = (2, 3), weights: tuple[float, ...] = (2 / 3, 4 / 3)) -> float:
    """Weighted mean of the entropies (bits) of the text's n-gram frequency distributions."""
    words = text.split()
    entropies = []
    for n in ns:
        counts = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
        freqs = t.tensor(list(counts.values()), dtype=t.float64)
        freqs = freqs / freqs.sum()
        entropies.append(-(freqs * freqs.log2()).sum().item())
    return sum(w * h for w, h in zip(weights, entropies)) / sum(weights)


if MAIN:
    tests.test_ngram_entropy(ngram_entropy)

# %%

def evaluate_edits(model, requests: list[Request], edits=None, n_fluency: int = 20) -> dict[str, float]:
    """CounterFact scores for independent edits (edits = (layer, u, r), or None for the unedited model)."""
    scores = {}
    new, true, owner = request_logprobs(model, requests, "rewrite", edits)
    scores["efficacy"] = efficacy_scores(new, true, owner)
    new, true, owner = request_logprobs(model, requests, "paraphrase", edits)
    scores["paraphrase"] = efficacy_scores(new, true, owner)
    new, true, owner = request_logprobs(model, requests, "neighbour", edits)
    scores["specificity"] = neighbourhood_specificity(new, true, owner)
    if not n_fluency:
        return scores
    entropies = []
    for i, req in enumerate(requests[:n_fluency]):
        hooks = []
        if edits is not None:
            layer, u, r = edits
            hooks = utils.rank_one_hooks(layer, u[i : i + 1], r[i : i + 1], t.zeros(1, dtype=t.long, device=u.device))
        text = utils.generate(model, req.generation_prompts[:1], n_tokens=50, seed=i, fwd_hooks=hooks)[0]
        entropies.append(ngram_entropy(text))
    scores["fluency"] = float(np.mean(entropies))
    return scores


def random_factors_like(u: Tensor, r: Tensor, seed: int = 0) -> tuple[Tensor, Tensor]:
    """For each ROME update outer(u[i], r[i]), a random rank-one update with the same Frobenius norm, in factored form."""
    us, rs = [], []
    for i in range(len(u)):
        delta = make_same_norm_random_rank_one((u.shape[1], r.shape[1]), (u[i].norm() * r[i].norm()).item(), seed=seed + i,
                                               device=u.device)
        row = delta[delta.norm(dim=1).argmax()]  # delta = outer(a, b) has every row parallel to b
        us.append(delta @ row / (row @ row))
        rs.append(row)
    return t.stack(us).to(u.device), t.stack(rs).to(r.device)


if MAIN:
    eval_cases = cases[:200]
    start = time.time()
    rome_keys, rome_vstar, rome_nll = rome_values(model, eval_cases, ROME_LAYER, prefixes)
    rome_u, rome_r = rome_factors_from(model, ROME_LAYER, rome_keys, rome_vstar, key_covariance[ROME_LAYER])
    wrong_u, wrong_r, _ = rome_factors(model, eval_cases, ROME_LAYER, prefixes, key_covariance[ROME_LAYER], position="last")
    random_u, random_r = random_factors_like(rome_u, rome_r)
    print(f"{2 * len(eval_cases)} edits in {time.time() - start:.0f}s; mean final NLL of the new object {rome_nll.mean():.3f}")
    part3_results = {
        "unedited": evaluate_edits(model, eval_cases),
        "ROME": evaluate_edits(model, eval_cases, (ROME_LAYER, rome_u, rome_r)),
        "random rank-one (same norm)": evaluate_edits(model, eval_cases, (ROME_LAYER, random_u, random_r)),
        "wrong position (last token)": evaluate_edits(model, eval_cases, (ROME_LAYER, wrong_u, wrong_r)),
    }
    part3_table = pd.DataFrame(part3_results).T
    part3_table["mean |delta W| / |W_out|"] = [
        0.0,
        *[((u.norm(dim=-1) * r.norm(dim=-1)).mean() / model.blocks[ROME_LAYER].mlp.W_out.norm()).item()
          for u, r in [(rome_u, rome_r), (random_u, random_r), (wrong_u, wrong_r)]],
    ]
    display(part3_table.style.format("{:.3f}"))

# %%

@t.no_grad()
def per_request_success(model, requests: list[Request], kind: str, edits) -> Tensor:
    """For each request, the fraction of its prompts of this kind on which the new object beats the true one."""
    new, true, owner = request_logprobs(model, requests, kind, edits)
    n = len(requests)
    return t.zeros(n).index_add(0, owner, (new > true).float()) / t.zeros(n).index_add(0, owner, t.ones(len(owner)))


if MAIN:
    sweep_facts = known_facts[:30]
    wrong_layers = list(range(0, model.cfg.n_layers, 2))
    start = time.time()
    sweep = {name: t.full((model.cfg.n_layers, len(sweep_facts)), float("nan"))
             for name in ["ROME", "random rank-one", "wrong position"]}
    for layer in tqdm(range(model.cfg.n_layers), desc="layer sweep"):
        cov = key_covariance[layer]
        u, r, _ = rome_factors(model, sweep_facts, layer, prefixes, cov)
        sweep["ROME"][layer] = per_request_success(model, sweep_facts, "paraphrase", (layer, u, r))
        sweep["random rank-one"][layer] = per_request_success(model, sweep_facts, "paraphrase",
                                                              (layer, *random_factors_like(u, r, seed=1000 * layer)))
        if layer in wrong_layers:
            u, r, _ = rome_factors(model, sweep_facts, layer, prefixes, cov, position="last")
            sweep["wrong position"][layer] = per_request_success(model, sweep_facts, "paraphrase", (layer, u, r))
    print(f"layer sweep: {time.time() - start:.0f}s")
    sweep_mean = {name: s.mean(-1) for name, s in sweep.items()}
    for name, mean in sweep_mean.items():
        print(f"{name + ' paraphrase by layer:':<38}", " ".join("  - " if x != x else f"{x:.2f}" for x in mean.tolist()))
    subject_row, last_row = last_subject_effect.mean(0), mean_tracing_effect[5]
    print(f"{'tracing effect, last subject token:':<38}", " ".join(f"{x:.3f}" for x in subject_row.tolist()))
    print(f"{'tracing effect, last token:':<38}", " ".join(f"{x:.3f}" for x in last_row.tolist()))

    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.1, 1]}, constrained_layout=True)
    utils.plot_trace_heatmap(axes[0], mean_tracing_effect,
                             f"Locate: causal tracing over {len(known_facts)} known facts", peak=TRACING_PEAK)
    layers = np.arange(model.cfg.n_layers)
    colours = {"ROME": "#5a189a", "wrong position": "#e85d04", "random rank-one": "#6c757d"}
    for name, success in sweep.items():
        keep = ~success[:, 0].isnan()
        mean = success[keep].mean(-1).numpy()
        sem = success[keep].std(-1).numpy() / np.sqrt(success.shape[1])
        axes[1].plot(layers[keep.numpy()], mean, "o-", color=colours[name], label=f"edit: {name}", ms=4)
        axes[1].fill_between(layers[keep.numpy()], mean - sem, mean + sem, color=colours[name], alpha=0.15)
    axes[1].axvline(ROME_LAYER, color="#adb5bd", ls=":", lw=1)
    axes[1].text(ROME_LAYER + 0.2, 1.0, f"ROME's layer ({ROME_LAYER})", fontsize=8, color="#6c757d", va="top")
    axes[1].set(xlabel="layer edited", ylabel="paraphrase success", ylim=(-0.02, 1.02),
                title=f"Edit: paraphrase success of {len(sweep_facts)} edits per layer")
    twin = axes[1].twinx()
    twin.plot(layers, subject_row.numpy(), "--", color="#5a189a", lw=1, alpha=0.7, label="trace: last subject token")
    twin.plot(layers, last_row.numpy(), "--", color="#e85d04", lw=1, alpha=0.7, label="trace: last token")
    twin.set_ylabel("tracing effect (dashed)")
    twin.set_ylim(bottom=min(0.0, float(min(subject_row.min(), last_row.min()))) * 1.1)
    handles = axes[1].get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="outside lower right", ncol=5, fontsize=8)
    plt.show()

# %%

def r2_gain_from_tracing(layer: Tensor, effect: Tensor, success: Tensor) -> tuple[float, float]:
    """R^2 of success regressed on layer (one-hot), and on layer (one-hot) plus the tracing effect."""
    onehot = t.nn.functional.one_hot(layer.long()).double()
    y = success.double()

    def r2(X: Tensor) -> float:
        coef = t.linalg.lstsq(X, y[:, None]).solution
        resid = y - (X @ coef).squeeze(-1)
        return 1 - (resid**2).sum().item() / ((y - y.mean()) ** 2).sum().item()

    return r2(onehot), r2(t.cat([onehot, effect.double()[:, None]], dim=1))


if MAIN:
    tests.test_r2_gain_from_tracing(r2_gain_from_tracing)

# %%

if MAIN:
    n_facts = len(sweep_facts)
    flat_layer = t.arange(model.cfg.n_layers).repeat_interleave(n_facts)
    flat_effect = last_subject_effect[:n_facts].T.reshape(-1)  # [n_layers * n_facts], layer-major like the sweep
    flat_success = sweep["ROME"].reshape(-1)
    r2_layer, r2_both = r2_gain_from_tracing(flat_layer, flat_effect, flat_success)
    overall_r = t.corrcoef(t.stack([flat_effect, flat_success]))[0, 1].item()
    print(f"R^2 from the layer alone:              {r2_layer:.3f}")
    print(f"R^2 from the layer + tracing effect:   {r2_both:.3f}   (gain {r2_both - r2_layer:.4f})")
    print(f"correlation of tracing effect and success over all (fact, layer) pairs: {overall_r:.3f}")

# %%

@t.no_grad()
def subject_resid(model, requests: list[Request], layer: int) -> Float[Tensor, "n_requests d_model"]:
    """The residual stream after block `layer` at the subject's last token of each request's own prompt."""
    name = f"blocks.{layer}.hook_resid_post"
    out = []
    for c in range(0, len(requests), 256):
        chunk = requests[c : c + 256]
        tokens, positions, _ = utils.key_batch(model, chunk, [""], locate_subject_tokens)
        _, cache = model.run_with_cache(tokens, names_filter=[name], stop_at_layer=layer + 1)
        out.append(cache[name][t.arange(len(chunk), device=tokens.device), positions])
    return t.cat(out)


def memit_targets(
    model, requests: list[Request], layer: int, prefixes: list[str], clamp_factor: float = 0.75, **kwargs
) -> tuple[Float[Tensor, "n_requests d_model"], Float[Tensor, "n_requests"]]:
    """MEMIT's residual targets z = h + delta after block `layer`, and the final NLL of each."""
    zs, nlls = [], []
    size = edit_chunk(model, layer, len(prefixes))
    for c in range(0, len(requests), size):
        chunk = requests[c : c + size]
        h = subject_resid(model, chunk, layer)
        batch = utils.build_value_batch(model, chunk, prefixes, locate_subject_tokens)
        delta, nll = optimize_value_delta(model, batch, layer, h.norm(dim=-1), clamp_factor=clamp_factor, **kwargs)
        zs.append(h + delta)
        nlls.append(nll)
    return t.cat(zs), t.cat(nlls)


if MAIN:
    tests.test_memit_targets(memit_targets, model, Request, subject_resid)

# %%

def memit_layer_delta(
    keys: Float[Tensor, "n d_mlp"], residuals: Float[Tensor, "n d_model"], cov: Float[Tensor, "d_mlp d_mlp"], lam: float
) -> Float[Tensor, "d_mlp d_model"]:
    """argmin_D |K D - R|^2 + lam tr(D^T C D)."""
    return t.linalg.solve(lam * cov + keys.T @ keys, keys.T @ residuals)


def memit_update(
    model,
    requests: list[Request],
    layers: list[int],
    z: Float[Tensor, "n_requests d_model"],
    covs: list[Tensor],
    prefixes: list[str],
    lam: float = 15_000.0,
) -> dict[int, Tensor]:
    """Spread the edits over `layers` (in place), one least-squares solve per layer. covs[j] belongs to layers[j]."""
    deltas = {}
    for j, layer in enumerate(layers):
        keys = random_prefix_keys(model, requests, layer, prefixes)
        gap = z - subject_resid(model, requests, layers[-1])
        residuals = gap / (len(layers) - j)
        delta = memit_layer_delta(keys.double(), residuals.double(), covs[j].double(), lam).float()
        model.blocks[layer].mlp.W_out.data += delta
        deltas[layer] = delta
    return deltas


if MAIN:
    tests.test_memit_layer_delta(memit_layer_delta)
    tests.test_memit_update(memit_update, model, Request, subject_resid, random_prefix_keys, memit_layer_delta)

# %%

MEMIT_LAYERS = list(range(ROME_LAYER - 4, ROME_LAYER + 1))  # five layers ending at ROME's


@contextmanager
def restore_weights_after(model, layers: list[int]) -> Iterator[None]:
    """Undo every change to these layers' W_out made inside the block."""
    saved = {layer: model.blocks[layer].mlp.W_out.data.clone() for layer in layers}
    try:
        yield
    finally:
        for layer, W in saved.items():
            model.blocks[layer].mlp.W_out.data.copy_(W)


def score_all(model, requests: list[Request]) -> dict[str, float]:
    """Efficacy, paraphrase and specificity of the requests on the model as it is now."""
    out = {}
    for kind, name in [("rewrite", "efficacy"), ("paraphrase", "paraphrase"), ("neighbour", "specificity")]:
        new, true, owner = request_logprobs(model, requests, kind)
        out[name] = (neighbourhood_specificity if kind == "neighbour" else efficacy_scores)(new, true, owner)
    return out


def run_memit(model, requests, layers, prefixes, covariance, lam=15_000.0) -> dict[str, float]:
    with restore_weights_after(model, layers):
        z, _ = memit_targets(model, requests, layers[-1], prefixes)
        memit_update(model, requests, layers, z, [covariance[layer] for layer in layers], prefixes, lam=lam)
        return score_all(model, requests)


def run_sequential_rome(model, requests, layer, prefixes, cov, checkpoints) -> dict[int, dict[str, float]]:
    """Apply ROME edits one after another; score the first n requests after n edits, for each n in checkpoints."""
    out = {}
    with restore_weights_after(model, [layer]):
        for i, request in enumerate(requests):
            model.blocks[layer].mlp.W_out.data += rome_edit(model, request, layer, prefixes, cov)
            if i + 1 in checkpoints:
                out[i + 1] = score_all(model, requests[: i + 1])
    return out


if MAIN:
    N_EDITS = [1, 10, 100]
    start = time.time()
    memit_results = {n: run_memit(model, eval_cases[:n], MEMIT_LAYERS, prefixes, key_covariance) for n in N_EDITS}
    print(f"MEMIT: {time.time() - start:.0f}s")
    start = time.time()
    sequential_results = run_sequential_rome(model, eval_cases[: max(N_EDITS)], ROME_LAYER, prefixes,
                                             key_covariance[ROME_LAYER], N_EDITS)
    print(f"sequential ROME: {time.time() - start:.0f}s")
    unedited_results = {n: score_all(model, eval_cases[:n]) for n in N_EDITS}  # the same requests, before any edit
    many_edits = pd.DataFrame(
        {(method, n): results[n] for method, results in
         [("unedited", unedited_results), ("MEMIT", memit_results), ("sequential ROME", sequential_results)] for n in N_EDITS}
    ).T
    display(many_edits.style.format("{:.3f}"))

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
    for ax, metric in zip(axes, ["efficacy", "paraphrase", "specificity"]):
        for method, results, colour in [("MEMIT", memit_results, "#2a9d8f"), ("sequential ROME", sequential_results, "#5a189a")]:
            ax.plot(N_EDITS, [results[n][metric] for n in N_EDITS], "o-", color=colour, label=method)
        ax.plot(N_EDITS, [unedited_results[n][metric] for n in N_EDITS], "o:", color="#adb5bd", label="unedited")
        ax.set(xscale="log", xlabel="number of edits", title=metric, ylim=(-0.02, 1.02))
    axes[0].legend(fontsize=8)
    plt.show()

# %%

if MAIN:
    my_request = Request(
        prompt="{} plays the sport of",  # "{}" marks where the subject goes
        subject="Michael Jordan",
        target_new="baseball",
        target_true="basketball",
    )
    my_prompts = [
        my_request.text,
        "Michael Jordan is famous for playing",
        "The sport Michael Jordan is best known for is",
        "LeBron James plays the sport of",
        "Michael Jordan was born in the state of",
    ]
    my_layer = ROME_LAYER
    
    my_delta = rome_edit(model, my_request, my_layer, prefixes, key_covariance[my_layer])
    rows = {}
    for label, delta in [("before", t.zeros_like(my_delta)), ("after", my_delta)]:
        with temporary_mlp_weight_edit(model, my_layer, delta):
            for target in [my_request.target_true, my_request.target_new]:
                rows[f"P({target}) {label}"] = continuation_logprobs(model, my_prompts, [target] * len(my_prompts)).exp().cpu()
            if label == "after":
                print("Edited model:", repr(utils.generate(model, [f"{my_request.subject} is"], n_tokens=40, seed=0)[0]))
    display(pd.DataFrame(rows, index=my_prompts).style.format("{:.3f}"))

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < A < B" or "A = B < C"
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

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("A = B = C"),
        "Q4": Interval("d", points=4),
        "Q5": Interval("b", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {
        "Q1": [0.2, 0.4, 0.6, 0.78],
        "Q2": [0.50, 0.74, 0.82, 0.90],
        "Q4": [0.6, 0.8, 0.9, 0.97],
        "Q5": [0.005, 0.05, 0.2, 0.5],
    }
    q = {}
    start = time.time()
    t.manual_seed(0)
    u, r, _ = rome_factors(model, eval_cases, 4, prefixes, key_covariance[4])
    q["Q1"] = evaluate_edits(model, eval_cases, (4, u, r), n_fluency=0)["paraphrase"]
    
    cov_1k = estimate_key_covariance(model, [ROME_LAYER], wikitext[:1000])[0]
    u, r = rome_factors_from(model, ROME_LAYER, rome_keys, rome_vstar, cov_1k)  # same keys and values as section 3
    q["Q2"] = evaluate_edits(model, eval_cases, (ROME_LAYER, u, r), n_fluency=0)["specificity"]
    
    q3_cases = cases[200:300]  # 100 cases the lesson never edited
    q3 = {"A": run_memit(model, q3_cases, MEMIT_LAYERS, prefixes, key_covariance)["specificity"]}
    W_out = model.blocks[ROME_LAYER].mlp.W_out
    with restore_weights_after(model, [ROME_LAYER]):
        norms = []
        for request in q3_cases:
            delta = rome_edit(model, request, ROME_LAYER, prefixes, key_covariance[ROME_LAYER])
            norms.append(delta.norm().item())
            W_out.data += delta
        q3["B"] = score_all(model, q3_cases)["specificity"]
    with restore_weights_after(model, [ROME_LAYER]):
        for i, norm in enumerate(norms):
            W_out.data += make_same_norm_random_rank_one(tuple(W_out.shape), norm, seed=i, device=W_out.device)
        q3["C"] = score_all(model, q3_cases)["specificity"]
    q3_unedited = score_all(model, q3_cases)["specificity"]
    
    q["Q4"] = run_memit(model, cases[:1000], MEMIT_LAYERS, prefixes, key_covariance)["efficacy"]
    
    mona_lisa = ["The Mona Lisa hangs in the city of"]
    q5_before = continuation_logprobs(model, mona_lisa, ["Rome"]).exp().item()
    with temporary_mlp_weight_edit(model, ROME_LAYER, louvre_delta):
        q["Q5"] = continuation_logprobs(model, mona_lisa, ["Rome"]).exp().item()
        q5_paris_after = continuation_logprobs(model, mona_lisa, ["Paris"]).exp().item()
    q5_paris_before = continuation_logprobs(model, mona_lisa, ["Paris"]).exp().item()
    print(f"key runs: {time.time() - start:.0f}s")
    
    for name, value in q.items():
        print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
    print(f"Q5: P(Rome) {q5_before:.4f} -> {q['Q5']:.4f}, P(Paris) {q5_paris_before:.4f} -> {q5_paris_after:.4f}")
    print("Q3 specificities:", {k: round(v, 3) for k, v in q3.items()}, f"(unedited {q3_unedited:.3f})",
          "->", Ranking.from_values(q3, eps=0.05).key_text)
    for name, value in q.items():
        assert letter(value, EDGES[name]) == quiz.questions[name].key, name
    assert quiz.questions["Q3"].grade(Ranking.from_values(q3, eps=0.05).key_text)[0] == quiz.questions["Q3"].out_of, "Q3"
    REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
        "Q1": [(f"layer {ROME_LAYER}", part3_results["ROME"]["paraphrase"]), ("unedited", part3_results["unedited"]["paraphrase"])],
        "Q2": [("20k contexts", part3_results["ROME"]["specificity"]), ("unedited", part3_results["unedited"]["specificity"])],
        "Q4": [("100 edits", memit_results[100]["efficacy"])],
        "Q5": [("before the edit", q5_before)],
    }
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.0), constrained_layout=True)
    for ax, name in zip(axes, ["Q1", "Q2", "Q4", "Q5"]):
        value, edges = q[name], EDGES[name]
        right = 1.0
        bounds = [0, *edges, right]
        for edge in edges:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i in range(5):
            y = 0.82 if name == "Q5" and i == 0 else 0.9  # keep the two narrowest bins legible
            ax.text((bounds[i] + bounds[i + 1]) / 2, y, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        for label, ref in REFERENCE[name]:
            y = 0.18 if name == "Q2" and label == "unedited" else 0.35
            ax.plot([ref], [y], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, y), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(-0.04, right + 0.04), ylim=(0, 1), yticks=[])
    ax = axes[4]
    for i, (label, value) in enumerate(q3.items()):
        ax.barh(i, value, color="#5a189a" if label != "C" else "#6c757d")
        ax.text(value + 0.01, i, f"{label}: {value:.2f}", va="center", fontsize=9)
    ax.axvline(q3_unedited, color="#adb5bd", ls=":")
    ax.set(title=f"Q3: {quiz.questions['Q3'].key_text}", xlim=(0, 1.15), yticks=[])
    print("The written key matches these runs.")
    plt.show()

# %%
