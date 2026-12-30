# %%


import os

# Lets torch.use_deterministic_algorithms(True) run matrix multiplies on a GPU (Part 3). It has to be set before the first CUDA call.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import random
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

chapter = "chapter1_transformer_interp"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part6_running_models_locally.tests as tests
import part6_running_models_locally.utils as utils

MAIN = __name__ == "__main__"
device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.set_num_threads(min(8, t.get_num_threads()))
print(f"device: {device}" + (f" ({t.cuda.get_device_name(0)}, {t.cuda.get_device_properties(0).total_memory / utils.GB:.0f} GB)" if device.type == "cuda" else ""))

# %%

def count_parameters(cfg: dict) -> dict[str, int]:
    """Parameters of a Gemma 3 text model: {"embedding", "per_layer", "total"}."""
    d, inter = cfg["hidden_size"], cfg["intermediate_size"]
    heads, kv_heads, head_dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    attention = d * heads * head_dim + 2 * d * kv_heads * head_dim + heads * head_dim * d + 2 * head_dim
    mlp = 3 * d * inter
    norms = 4 * d
    per_layer = attention + mlp + norms
    embedding = cfg["vocab_size"] * d
    return {"embedding": embedding, "per_layer": per_layer, "total": embedding + cfg["num_hidden_layers"] * per_layer + d}


if MAIN:
    tests.test_count_parameters(count_parameters)

# %%

counts = count_parameters(utils.GEMMA_3_1B)
print(f"Gemma 3 1B: {counts['total']:,} parameters, {counts['embedding']:,} of them ({counts['embedding'] / counts['total']:.0%}) in the embedding matrix")
print(f"Weights in bf16: {2 * counts['total'] / utils.GB:.3f} GB; in fp32: {4 * counts['total'] / utils.GB:.3f} GB")

# %%

def kv_cache_bytes(cfg: dict, n_tokens: int, batch: int, bytes_per_value: float) -> float:
    """Bytes in the KV cache of `batch` prompts of `n_tokens` tokens, remembering only a sliding window in sliding layers."""
    per_token = 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * bytes_per_value  # a key and a value
    remembered = sum(
        n_tokens if kind == "full_attention" else min(n_tokens, cfg["sliding_window"]) for kind in cfg["layer_types"]
    )
    return batch * remembered * per_token


if MAIN:
    tests.test_kv_cache_bytes(kv_cache_bytes)

# %%

all_full = {**utils.GEMMA_3_1B, "layer_types": ["full_attention"] * 26}
for n in (2048, 8192):
    windowed, naive = kv_cache_bytes(utils.GEMMA_3_1B, n, 1, 2) / utils.GB, kv_cache_bytes(all_full, n, 1, 2) / utils.GB
    print(f"{n:>5} tokens, one prompt, bf16: KV cache {windowed:.3f} GB (if every layer looked at everything: {naive:.3f} GB)")

# %%

def estimate_inference_memory(
    cfg: dict, n_tokens: int, batch: int, weight_bits: int, compute_bytes: float, mask_bytes: float = 0
) -> dict[str, float]:
    """GB of weights, KV cache and working memory for a forward pass over `batch` prompts of `n_tokens` tokens."""
    counts = count_parameters(cfg)
    layers = counts["total"] - counts["embedding"]
    weights = counts["embedding"] * compute_bytes + layers * weight_bits / 8
    if weight_bits == 4:
        weights += layers * 4 / 64  # one float32 scale per block of 64 weights
    kv_cache = kv_cache_bytes(cfg, n_tokens, batch, compute_bytes)
    activations = 3 * batch * n_tokens * cfg["intermediate_size"] * compute_bytes + mask_bytes * batch * n_tokens**2
    parts = {"weights": weights / utils.GB, "kv_cache": kv_cache / utils.GB, "activations": activations / utils.GB}
    return {**parts, "total": sum(parts.values())}


if MAIN:
    tests.test_estimate_inference_memory(estimate_inference_memory)

# %%

def measure_peak_memory(fn):
    """Call `fn()`; return (its result, peak GPU memory in GB above the memory allocated before the call)."""
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    before = t.cuda.memory_allocated()
    result = fn()
    t.cuda.synchronize()
    return result, (t.cuda.max_memory_allocated() - before) / utils.GB


if MAIN:
    tests.test_measure_peak_memory(measure_peak_memory)

# %%

if MAIN:
    def load_and_prefill(dtype: t.dtype, n_tokens: int, batch: int) -> float:
        """Load Gemma in `dtype`, read `batch` prompts of `n_tokens` random tokens, and return the KV cache it holds, in GB."""
        model = AutoModelForCausalLM.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION, dtype=dtype, device_map={"": device}).eval()
        ids = t.randint(1000, 200_000, (batch, n_tokens), device=device)
        with t.no_grad():
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        return utils.kv_cache_nbytes(out.past_key_values) / utils.GB
    
    
    rows = []
    for dtype, n_tokens, batch in [(t.bfloat16, 2048, 1), (t.bfloat16, 8192, 1), (t.bfloat16, 8192, 4), (t.float32, 2048, 1)]:
        bits, compute_bytes = (32, 4) if dtype == t.float32 else (16, 2)
        kv_measured, peak = measure_peak_memory(lambda: load_and_prefill(dtype, n_tokens, batch))
        utils.free_gpu()
        first = estimate_inference_memory(utils.GEMMA_3_1B, n_tokens, batch, bits, compute_bytes)
        masks = estimate_inference_memory(utils.GEMMA_3_1B, n_tokens, batch, bits, compute_bytes, mask_bytes=4)
        rows.append({
            "setting": f"{utils.PRECISION_NAMES[bits]}, {n_tokens:,} tokens, batch {batch}",
            "KV est": first["kv_cache"], "KV measured": kv_measured,
            "estimate": first["total"], "estimate + masks": masks["total"], "measured peak": peak,
        })
    memory = pd.DataFrame(rows).set_index("setting")
    memory["first estimate off by"] = (memory["estimate"] / memory["measured peak"] - 1).map("{:+.1%}".format)
    memory["with masks off by"] = (memory["estimate + masks"] / memory["measured peak"] - 1).map("{:+.1%}".format)
    display(memory.round(3))
    utils.plot_memory_table([
        {"label": f"{name.split(',', 1)[0]}\n{name.split(',', 1)[1]}", "estimate_gb": r["estimate + masks"], "measured_gb": r["measured peak"]}
        for name, r in memory.iterrows()
    ])

# %%

def topk_agreement(logits_a: t.Tensor, logits_b: t.Tensor, k: int = 1) -> float:
    """Mean over positions of |top-k(a) ∩ top-k(b)| / k."""
    top_a = logits_a.topk(k, dim=-1).indices
    top_b = logits_b.topk(k, dim=-1).indices
    shared = (top_a[..., :, None] == top_b[..., None, :]).any(-1).sum(-1)
    return (shared.float() / k).mean().item()


if MAIN:
    tests.test_topk_agreement(topk_agreement)

# %%

def mean_kl_divergence(logits_p: t.Tensor, logits_q: t.Tensor) -> float:
    """Mean over positions of KL(softmax(p) || softmax(q)), computed in float64 from log-probabilities."""
    log_p = logits_p.double().log_softmax(-1)
    log_q = logits_q.double().log_softmax(-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1).mean().item()


if MAIN:
    tests.test_mean_kl_divergence(mean_kl_divergence)

# %%

def compare_logits(logits_a: t.Tensor, logits_b: t.Tensor) -> dict[str, float]:
    """Four views of how far apart two models' logits are."""
    return {
        "max_abs_logit": (logits_a.double() - logits_b.double()).abs().max().item(),
        "max_abs_logprob": (logits_a.double().log_softmax(-1) - logits_b.double().log_softmax(-1)).abs().max().item(),
        "top1": topk_agreement(logits_a, logits_b, 1),
        "kl": mean_kl_divergence(logits_a, logits_b),
    }


if MAIN:
    tests.test_compare_logits(compare_logits)

# %%

def layerwise_parity(states_a: list[t.Tensor], states_b: list[t.Tensor], center: bool) -> list[float]:
    """Relative error ||a - b|| / ||a|| of each pair of layers, optionally after removing each vector's mean over d_model."""
    errors = []
    for a, b in zip(states_a, states_b):
        a, b = a.double(), b.double()
        if center:
            a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
        errors.append(((a - b).norm() / a.norm()).item())
    return errors


if MAIN:
    tests.test_layerwise_parity(layerwise_parity)

# %%

def generations_equal(tokens_a: list[int], tokens_b: list[int]) -> tuple[bool, int | None]:
    """(identical, index of the first difference or None)."""
    for i, (x, y) in enumerate(zip(tokens_a, tokens_b)):
        if x != y:
            return False, i
    if len(tokens_a) != len(tokens_b):
        return False, min(len(tokens_a), len(tokens_b))
    return True, None


if MAIN:
    tests.test_generations_equal(generations_equal)

# %%

if MAIN:
    from transformer_lens import HookedTransformer
    
    gpt2_tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=utils.GPT2_REVISION)
    hf_gpt2 = AutoModelForCausalLM.from_pretrained("gpt2", revision=utils.GPT2_REVISION).eval()
    tl_default = HookedTransformer.from_pretrained("gpt2", revision=utils.GPT2_REVISION, device="cpu")
    tl_raw = HookedTransformer.from_pretrained(
        "gpt2", revision=utils.GPT2_REVISION, device="cpu", fold_ln=False, center_writing_weights=False, center_unembed=False
    )
    prompt = "The Eiffel Tower is in Paris, and the Louvre museum is also in the city of Paris."
    gpt2_tokens = gpt2_tokenizer(prompt, return_tensors="pt")["input_ids"]
    with t.no_grad():
        hf_out = hf_gpt2(gpt2_tokens, output_hidden_states=True)
        tl_logits_default, cache_default = tl_default.run_with_cache(gpt2_tokens)
        tl_logits_raw, cache_raw = tl_raw.run_with_cache(gpt2_tokens)
    print(f"{gpt2_tokens.shape[1]} tokens")
    print(pd.DataFrame({
        "default TransformerLens": compare_logits(hf_out.logits, tl_logits_default),
        "no processing": compare_logits(hf_out.logits, tl_logits_raw),
    }).map("{:.3g}".format))

# %%

if MAIN:
    hf_states = [hf_out.hidden_states[i] for i in range(12)]
    states_default = [cache_default[f"blocks.{i}.hook_resid_pre"] for i in range(12)]
    states_raw = [cache_raw[f"blocks.{i}.hook_resid_pre"] for i in range(12)]
    curves = {
        "default, as they are": layerwise_parity(hf_states, states_default, center=False),
        "default, centred": layerwise_parity(hf_states, states_default, center=True),
        "no processing": layerwise_parity(hf_states, states_raw, center=False),
        "control: next layer": layerwise_parity(hf_states[:-1], states_raw[1:], center=False),
    }
    print(pd.DataFrame({name: pd.Series(values) for name, values in curves.items()}).iloc[[0, 3, 6, 9, 10]].map("{:.2e}".format))
    utils.plot_layer_parity(curves)

# %%

if MAIN:
    with t.no_grad():
        hf_new = hf_gpt2.generate(gpt2_tokens, max_new_tokens=20, do_sample=False, pad_token_id=gpt2_tokenizer.eos_token_id)[0, gpt2_tokens.shape[1]:].tolist()
        tl_new = tl_default.generate(gpt2_tokens, max_new_tokens=20, do_sample=False, verbose=False)[0, gpt2_tokens.shape[1]:].tolist()
    same, first_difference = generations_equal(hf_new, tl_new)
    print(f"greedy generations equal: {same} (first difference: {first_difference})")
    print(repr(gpt2_tokenizer.decode(hf_new)))
    del hf_gpt2, tl_default, tl_raw, cache_default, cache_raw

# %%

def seed_everything(seed: int) -> None:
    """Seed Python's `random`, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(seed)


if MAIN:
    tests.test_seed_everything(seed_everything)

# %%

def run_twice(fn, deterministic: bool) -> float:
    """Largest absolute difference between two calls of `fn()` under the given deterministic-algorithms mode."""
    before = t.are_deterministic_algorithms_enabled()
    t.use_deterministic_algorithms(deterministic)
    try:
        first, second = fn(), fn()
    finally:
        t.use_deterministic_algorithms(before)
    return (first.double() - second.double()).abs().max().item()


if MAIN:
    tests.test_run_twice(run_twice)

# %%

if MAIN:
    seed_everything(0)
    model = AutoModelForCausalLM.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION, dtype=t.bfloat16, device_map={"": device}).eval()
    batch_ids = t.randint(1000, 200_000, (8, 512), device=device)
    
    
    def next_logits(ids: t.Tensor) -> t.Tensor:
        with t.no_grad():
            return model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()
    
    
    def scatter_sum() -> t.Tensor:
        """A million random values added into 100 slots."""
        generator = t.Generator(device=device).manual_seed(0)
        slots = t.randint(0, 100, (1_000_000,), device=device, generator=generator)
        values = t.randn(1_000_000, device=device, generator=generator)
        return t.zeros(100, device=device).index_add_(0, slots, values)
    
    
    print(f"forward pass, twice:           off {run_twice(lambda: next_logits(batch_ids), False):.3g}   on {run_twice(lambda: next_logits(batch_ids), True):.3g}")
    print(f"index_add_ of 1M values, twice: off {run_twice(scatter_sum, False):.3g}   on {run_twice(scatter_sum, True):.3g}")
    alone, in_batch = next_logits(batch_ids[:1])[0], next_logits(batch_ids)[0]
    t.use_deterministic_algorithms(True)
    alone_det, in_batch_det = next_logits(batch_ids[:1])[0], next_logits(batch_ids)[0]
    t.use_deterministic_algorithms(False)
    print(
        f"prompt 0 alone against inside a batch of 8: largest logit difference {(alone - in_batch).abs().max():.3g} "
        f"(deterministic algorithms on: {(alone_det - in_batch_det).abs().max():.3g}); "
        f"same top-1 token: {bool(alone.argmax() == in_batch.argmax())}"
    )
    del model
    utils.free_gpu()

# %%

def load_quantized(model_id: str, revision: str, bits: int, device, from_pretrained=AutoModelForCausalLM.from_pretrained):
    """Load `model_id` at 32, 16, 8 or 4 bits and return it in eval mode."""
    if bits == 32:
        kwargs = {"dtype": t.float32}
    elif bits == 16:
        kwargs = {"dtype": t.bfloat16}
    elif bits == 8:
        kwargs = {"dtype": t.bfloat16, "quantization_config": BitsAndBytesConfig(load_in_8bit=True)}
    elif bits == 4:
        config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=t.bfloat16)
        kwargs = {"dtype": t.bfloat16, "quantization_config": config}
    else:
        raise ValueError(f"bits must be 32, 16, 8 or 4, got {bits}")
    return from_pretrained(model_id, revision=revision, device_map={"": device}, **kwargs).eval()


if MAIN:
    tests.test_load_quantized(load_quantized)

# %%

def layer_relative_error(ref_states: t.Tensor, states: t.Tensor, mask: t.Tensor) -> t.Tensor:
    """Mean over the positions in `mask` of ||x - x_ref|| / ||x_ref||, for every layer. Shape (layers,)."""
    ref = ref_states.double()
    error = (states.double() - ref).norm(dim=-1)[:, mask]
    return (error / ref.norm(dim=-1)[:, mask]).mean(-1)


if MAIN:
    tests.test_layer_relative_error(layer_relative_error)

# %%

def feature_agreement(acts_a: t.Tensor, acts_b: t.Tensor, k: int) -> dict[str, float]:
    """Overlap of the strongest active features, and correlation of the feature activations, averaged over positions."""
    def strongest_on(acts: t.Tensor) -> t.Tensor:
        top = acts.topk(k, dim=-1)
        return t.zeros_like(acts, dtype=t.bool).scatter_(-1, top.indices, top.values > 0)

    on_a, on_b = strongest_on(acts_a), strongest_on(acts_b)
    counted = on_a.sum(-1) > 0
    overlap = ((on_a & on_b).sum(-1)[counted] / on_a.sum(-1)[counted]).mean().item()
    a, b = acts_a.double() - acts_a.double().mean(-1, keepdim=True), acts_b.double() - acts_b.double().mean(-1, keepdim=True)
    scale = a.norm(dim=-1) * b.norm(dim=-1)
    varies = scale > 0
    correlation = ((a * b).sum(-1)[varies] / scale[varies]).mean().item()
    return {"overlap": overlap, "correlation": correlation}


if MAIN:
    tests.test_feature_agreement(feature_agreement)

# %%

if MAIN:
    def load_and_read(bits: int, n_tokens: int) -> float:
        """Load Gemma at `bits` bits, read one prompt of `n_tokens` random tokens, and return the weights' size in GB."""
        before = t.cuda.memory_allocated()
        model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, bits, device)
        footprint = (t.cuda.memory_allocated() - before) / utils.GB
        with t.no_grad():
            model(input_ids=t.randint(1000, 200_000, (1, n_tokens), device=device), logits_to_keep=1)
        return footprint
    
    
    rows = []
    for bits in utils.BITS:
        weights_measured, peak = measure_peak_memory(lambda: load_and_read(bits, 2048))
        utils.free_gpu()
        estimate = estimate_inference_memory(utils.GEMMA_3_1B, 2048, 1, bits, 4 if bits == 32 else 2, mask_bytes=4)
        rows.append({"precision": utils.PRECISION_NAMES[bits], "weights est": estimate["weights"], "weights measured": weights_measured,
                     "peak est": estimate["total"], "peak measured": peak})
    display(pd.DataFrame(rows).set_index("precision").round(3))

# %%

if MAIN:
    tokenizer = AutoTokenizer.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION)
    windows = utils.load_text_windows(tokenizer, 32, 63)
    set_a, set_b = windows[:16], windows[16:]
    mask_a = utils.scored_positions(set_a)
    sae = utils.load_sae(utils.LAYER, device)
    K = 20
    print(f"{set_a.shape[0]} windows of {set_a.shape[1]} tokens in set A: {int(mask_a.sum())} counted positions")
    
    ladder: dict = {}
    for bits in utils.BITS:
        model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, bits, device)
        states, logits = utils.run_gemma(model, set_a)
        if bits == 32:
            ref_states, ref_logits = states, logits
            ref_features = utils.sae_features(sae, ref_states[utils.LAYER][mask_a])
            states_b, _ = utils.run_gemma(model, set_b)
            again, _ = utils.run_gemma(model, set_a)
            features_b = utils.sae_features(sae, states_b[utils.LAYER][mask_a])
            ladder["again"] = {"error": layer_relative_error(ref_states, again, mask_a), **feature_agreement(ref_features, utils.sae_features(sae, again[utils.LAYER][mask_a]), K)}
            ladder["different prompts"] = {"error": layer_relative_error(ref_states, states_b, mask_a), **feature_agreement(ref_features, features_b, K)}
            del states_b, again, features_b
        else:
            features = utils.sae_features(sae, states[utils.LAYER][mask_a])
            kl = np.mean([mean_kl_divergence(ref_logits[i : i + 2][mask_a[i : i + 2]], logits[i : i + 2][mask_a[i : i + 2]]) for i in range(0, 16, 2)])
            ladder[bits] = {
                "error": layer_relative_error(ref_states, states, mask_a),
                "top1": topk_agreement(ref_logits[mask_a], logits[mask_a], 1),
                "kl": float(kl),
                **feature_agreement(ref_features, features, K),
                "states": states, "predictions": logits.argmax(-1),
            }
        del model, logits
        utils.free_gpu()
    ref_predictions = ref_logits.argmax(-1)
    table = pd.DataFrame({utils.PRECISION_NAMES[b]: {k: ladder[b][k] for k in ("top1", "kl", "overlap", "correlation")} for b in (16, 8, 4)}).T
    table.columns = ["same next token", "mean KL (nats)", f"top-{K} feature overlap", "feature correlation"]
    table.loc["fp32 again"] = [1.0, 0.0, ladder["again"]["overlap"], ladder["again"]["correlation"]]
    table.loc["different prompts"] = [np.nan, np.nan, ladder["different prompts"]["overlap"], ladder["different prompts"]["correlation"]]
    display(table.round(4))
    curves = {b: ladder[b]["error"].tolist() for b in (16, 8, 4)}
    curves |= {"fp32 again": ladder["again"]["error"].tolist(), "different prompts": ladder["different prompts"]["error"].tolist()}
    overlaps = {b: ladder[b]["overlap"] for b in (16, 8, 4)} | {"fp32 again": ladder["again"]["overlap"], "different prompts": ladder["different prompts"]["overlap"]}
    print(pd.DataFrame({utils.PRECISION_NAMES.get(k, k): [v[layer] for layer in (0, 6, 13, 20, 25)] for k, v in curves.items()}, index=[f"after layer {layer}" for layer in (0, 6, 13, 20, 25)]).map("{:.4f}".format))
    utils.plot_drift_ladder(curves, overlaps, K, utils.LAYER)

# %%

if MAIN:
    pairs = utils.ioi_pairs(gpt2_tokenizer, 16)
    two_logits, final_hidden = {}, {}
    for run_name, dtype in (("fp32", t.float32), ("bf16", t.bfloat16), ("bf16, run again", t.bfloat16)):
        model = AutoModelForCausalLM.from_pretrained("gpt2", revision=utils.GPT2_REVISION, dtype=dtype, device_map={"": device}).eval()
        runs = [(pair, *utils.patch_every_head(model, pair["clean_ids"], pair["corrupt_ids"])) for pair in pairs]
        two_logits[run_name] = t.stack([logits[:, [pair["first"], pair["second"]]] for pair, logits, _ in runs])  # (pair, row, name), in the model's precision
        final_hidden[run_name] = t.stack([hidden for _, _, hidden in runs])  # (pair, row, d_model), also in the model's precision
        unembed = model.lm_head.weight.detach()  # (vocab, d_model); the last one we keep is the bf16 model's
        del model, runs
        utils.free_gpu()
    
    
    def bf16_spacing(logits: t.Tensor) -> float:
        """The rule from the exercise above, for the largest of these logits."""
        return 2.0 ** (np.floor(np.log2(logits.abs().max().item())) - 7)
    
    
    def head_effects(logit_diff: t.Tensor) -> t.Tensor:
        """Row 0 of every pair is the run without a patch: subtract it from the other 144. Shape (pair, head)."""
        logit_diff = logit_diff.double().cpu()
        return logit_diff[:, 1:] - logit_diff[:, :1]
    
    
    effects = {run_name: head_effects(logits[..., 0].double() - logits[..., 1].double()) for run_name, logits in two_logits.items()}
    # the same bf16 runs with the unembedding centred, as TransformerLens does it, and rounded to bf16 again
    centred = (unembed.float() - unembed.float().mean(0)).bfloat16()
    centred_logits = t.stack([hidden @ centred[[pair["first"], pair["second"]]].T for pair, hidden in zip(pairs, final_hidden["bf16"])])
    effects["bf16, centred"] = head_effects(centred_logits[..., 0].double() - centred_logits[..., 1].double())
    example_rows = {"no patch": 0} | {f"head {layer}.{head}": 1 + 12 * layer + head for layer, head in ((0, 0), (3, 0), (5, 5), (9, 9))}
    example = {}
    for run_name in ("fp32", "bf16"):
        for column, name in enumerate((pairs[0]["first"], pairs[0]["second"])):
            example[f"{gpt2_tokenizer.decode(name)!r} {run_name}"] = [two_logits[run_name][0, row, column].item() for row in example_rows.values()]
        example[f"effect {run_name}"] = [effects[run_name][0, row - 1].item() if row else np.nan for row in example_rows.values()]
    print(pd.DataFrame(example, index=list(example_rows)).round(3).to_string())
    print(f"\npredicted spacing: {bf16_spacing(two_logits['bf16'][:, 0]):g} for the raw logits (up to {two_logits['bf16'][:, 0].abs().max():.0f} in size), "
          f"{bf16_spacing(centred_logits[:, 0]):g} for the centred ones (up to {centred_logits[:, 0].abs().max():.1f})")

# %%

def sign_errors(reference: t.Tensor, measured: t.Tensor) -> dict[str, float]:
    """Shares of the nonzero reference effects measured as exactly 0 or with the opposite sign, and the largest one lost."""
    real = reference != 0
    ref, got = reference[real], measured[real]
    zero = got == 0
    flipped = ref.sign() * got.sign() < 0
    lost = zero | flipped
    largest = ref.abs()[lost].max().item() if lost.any() else 0.0
    return {"zero": zero.double().mean().item(), "flipped": flipped.double().mean().item(), "largest": largest}


if MAIN:
    tests.test_sign_errors(sign_errors)

# %%

if MAIN:
    def rounding_row(measured: t.Tensor, reference: t.Tensor = effects["fp32"]) -> dict[str, float]:
        errors = sign_errors(reference, measured)
        return {"exactly 0": errors["zero"], "wrong sign": errors["flipped"], "largest effect lost": errors["largest"]}
    
    
    converted = two_logits["bf16"].float()
    rounding_rows = {
        "bf16": rounding_row(effects["bf16"]),
        "bf16, run again": rounding_row(effects["bf16, run again"]),
        "bf16, then .float()": rounding_row(head_effects(converted[..., 0] - converted[..., 1])),
        "bf16, centred": rounding_row(effects["bf16, centred"]),
        "bf16, mean over 16 pairs": rounding_row(effects["bf16"].mean(0), effects["fp32"].mean(0)),
    }
    print(pd.DataFrame(rounding_rows).T.round(3).to_string())
    print(f"\nhalf of the fp32 effects are smaller than {effects['fp32'].abs().median():.3f} logits, and the largest is {effects['fp32'].abs().max():.2f}")
    for run_name in ("bf16", "bf16, centred"):
        sizes = effects[run_name].abs().unique()[:4].tolist()
        print(f"{run_name}: the smallest sizes of effect it shows are {', '.join(f'{x:g}' for x in sizes)}")

# %%

if MAIN:
    model = AutoModelForCausalLM.from_pretrained("gpt2", revision=utils.GPT2_REVISION, dtype=t.float64, device_map={"": device}).eval()
    fp64_logits = utils.patch_every_head(model, pairs[0]["clean_ids"], pairs[0]["corrupt_ids"])[0][None, :, [pairs[0]["first"], pairs[0]["second"]]]
    effects_fp64 = head_effects(fp64_logits[..., 0] - fp64_logits[..., 1])
    del model
    utils.free_gpu()
    print(f"fp32 against fp64, 144 effects: {sign_errors(effects_fp64, effects['fp32'][:1])}")
    print(f"largest error of fp32: {(effects['fp32'][:1] - effects_fp64).abs().max():.1g} logits")

# %%

def precise_logit_diff(hidden: t.Tensor, unembed: t.Tensor, first: int, second: int) -> t.Tensor:
    """Logit of `first` minus logit of `second` for every row, from a bf16 model's final hidden state. Shape (rows,)."""
    return hidden.float() @ (unembed[first].float() - unembed[second].float())


if MAIN:
    tests.test_precise_logit_diff(precise_logit_diff)

# %%

if MAIN:
    effects["bf16, fp32 readout"] = head_effects(
        t.stack([precise_logit_diff(hidden, unembed, pair["first"], pair["second"]) for pair, hidden in zip(pairs, final_hidden["bf16"])])
    )
    rounding_rows["bf16, fp32 readout"] = rounding_row(effects["bf16, fp32 readout"])
    readings = ["bf16", "bf16, centred", "bf16, fp32 readout"]
    print(pd.DataFrame(rounding_rows).T.loc[readings].round(3).to_string())
    
    wrong_now = effects["bf16, fp32 readout"].sign() * effects["fp32"].sign() < 0
    former_zeros, size = effects["bf16"] == 0, effects["fp32"].abs()
    print(f"\nof the {int(former_zeros.sum())} effects that were exactly 0, {int((former_zeros & wrong_now).sum())} now have the wrong sign")
    for low, high in ((0, 0.005), (0.005, 0.02), (0.02, 0.1), (0.1, 10)):
        here = (size >= low) & (size < high)
        print(f"effects of {low:g} to {high:g} logits in fp32: {wrong_now[here].double().mean():4.0%} of {int(here.sum())} have the wrong sign")
    spacings = {name: bf16_spacing(logits[:, 0]) for name, logits in (("bf16", two_logits["bf16"]), ("bf16, centred", centred_logits))}
    utils.plot_rounding(effects["fp32"], {name: effects[name] for name in readings}, spacings)

# %%

if MAIN:
    from itertools import combinations
    
    
    def floor_rule(reference: t.Tensor, measured: t.Tensor) -> dict[str, str]:
        """The floor from two pairs of prompts, judged on the other pairs: mean and middle 95% over every choice of the two, and the worst choice."""
        gap = (measured - reference).abs().amax(-1)  # the largest gap of each pair of prompts
        results, wrong_counts = [], []
        for chosen in combinations(range(len(gap)), 2):
            others = [i for i in range(len(gap)) if i not in chosen]
            floor = gap[list(chosen)].max()
            right = measured[others].sign() * reference[others].sign() > 0
            reported = measured[others].abs() > floor
            wrong_counts.append((int((reported & ~right).sum()), int(reported.sum())))
            results.append([floor, reported.double().mean(), wrong_counts[-1][0] / wrong_counts[-1][1], (right & ~reported).sum() / right.sum()])
        results = t.tensor(results, dtype=t.float64)
        low, high = results.quantile(t.tensor([0.025, 0.975], dtype=t.float64), dim=0)
        names = ("floor (logits)", "reported", "reported: wrong sign", "right sign: held back")
        row = {name: f"{m:.3f} [{a:.3f}, {b:.3f}]" for name, m, a, b in zip(names, results.mean(0).tolist(), low.tolist(), high.tolist())}
        wrong, reported = max(wrong_counts, key=lambda counts: counts[0] / counts[1])
        return row | {"worst choice": f"{wrong} of {reported}"}
    
    
    print(pd.DataFrame({name: floor_rule(effects["fp32"], effects[name]) for name in readings}).T.to_string())

# %%

if MAIN:
    play_prompt = "The three primary colours are red, blue and"
    play_ids = tokenizer(play_prompt, return_tensors="pt")["input_ids"].to(device)
    play_rows = {}
    for bits in utils.BITS:
        model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, bits, device)
        with t.no_grad():
            probs = model(input_ids=play_ids).logits[0, -1].float().softmax(-1)
        top = probs.topk(5)
        play_rows[utils.PRECISION_NAMES[bits]] = [f"{tokenizer.decode(i)!r} {p:.2f}" for i, p in zip(top.indices.tolist(), top.values.tolist())]
        del model
        utils.free_gpu()
    display(pd.DataFrame(play_rows, index=[f"#{i + 1}" for i in range(5)]))

# %%

def prompt_hash(tokens: t.Tensor) -> str:
    """The first 16 hex characters of a SHA-256 of the shape and the token ids."""
    digest = hashlib.sha256()
    digest.update(str(tuple(tokens.shape)).encode())
    digest.update(tokens.cpu().to(t.int64).contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


if MAIN:
    tests.test_prompt_hash(prompt_hash)

# %%

class DiskActivationStore:
    """Activations on disk, with the provenance that produced them, checked at load time."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / f"{name}.safetensors"

    def save(self, name: str, acts: t.Tensor, provenance: dict) -> None:
        """Write `acts` and its provenance (plus dtype and shape) to `<name>.safetensors`."""
        metadata = {key: str(value) for key, value in provenance.items()}
        metadata |= {"dtype": str(acts.dtype), "shape": str(tuple(acts.shape))}
        save_file({"acts": acts.contiguous().cpu()}, str(self.path(name)), metadata=metadata)

    def load(self, name: str, expected: dict) -> t.Tensor:
        """Read the activations back, after checking that every key of `expected` matches what was saved."""
        if not self.path(name).exists():
            raise FileNotFoundError(f"no activations called {name!r} in {self.root}")
        with safe_open(str(self.path(name)), "pt") as f:
            saved = f.metadata() or {}
            for key, want in expected.items():
                if saved.get(key) != str(want):
                    raise ValueError(f"{name!r}: {key} is {saved.get(key)!r} in the file but you asked for {str(want)!r}")
            return f.get_tensor("acts")


if MAIN:
    tests.test_disk_activation_store(DiskActivationStore)

# %%

if MAIN:
    store = DiskActivationStore(tempfile.mkdtemp(prefix="activation_store_"))
    saved_acts = ladder[16]["states"][utils.LAYER]
    provenance = {"model": utils.MODEL_ID, "revision": utils.MODEL_REVISION, "layer": utils.LAYER, "precision": "bf16", "prompt_hash": prompt_hash(set_a)}
    store.save("gemma_layer13_setA", saved_acts, provenance)
    print(f"saved {tuple(saved_acts.shape)} {saved_acts.dtype}, {store.path('gemma_layer13_setA').stat().st_size / 1e6:.1f} MB")
    attempts = {
        "the same provenance": provenance,
        "a different revision": {**provenance, "revision": "main"},
        "different prompts": {**provenance, "prompt_hash": prompt_hash(set_b)},
        "another precision": {**provenance, "precision": "int8"},
    }
    for label, expected in attempts.items():
        try:
            loaded = store.load("gemma_layer13_setA", expected)
            print(f"{label:<22} loaded, identical to what was saved: {bool(t.equal(loaded, saved_acts))}")
        except ValueError as error:
            print(f"{label:<22} refused: {error}")

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # e.g. "A < B = C"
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

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    
    quiz = Quiz(
        {
            "Q1": Interval("c", points=2),
            "Q2": Interval("b", points=3),
            "Q3": Ranking("C < A = B"),
            "Q4": Interval("d", points=3),
            "Q5": Interval("c", points=3),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        """Which of five intervals a-e a value falls in, for four ascending edges."""
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    chunks = [(0, 6), (6, 11), (11, 16)]  # three disjoint sets of windows, to see how much a number moves with the text
    
    
    def per_chunk(fn) -> list[float]:
        return [fn(lo, hi) for lo, hi in chunks]
    
    
    # Q1: arithmetic
    q1 = kv_cache_bytes(utils.GEMMA_3_1B, 8192, 4, 2) / utils.GB
    
    # Q2: every head of Gemma patched, read from the bf16 logits and with the readout in fp32
    gemma_pairs = utils.ioi_pairs(tokenizer, 16)
    gemma_diffs, gemma_logits = {"fp32": [], "bf16": [], "fp32 readout": []}, []
    for bits in (32, 16):
        model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, bits, device)
        for pair in gemma_pairs:
            logits, hidden = utils.patch_every_head(model, pair["clean_ids"], pair["corrupt_ids"])
            gemma_diffs["fp32" if bits == 32 else "bf16"].append(logits[:, pair["first"]].double() - logits[:, pair["second"]].double())
            if bits == 16:
                gemma_logits += logits[0, [pair["first"], pair["second"]]].tolist()
                gemma_diffs["fp32 readout"].append(precise_logit_diff(hidden, model.lm_head.weight.detach(), pair["first"], pair["second"]))
        del model, logits, hidden
        utils.free_gpu()
    gemma_effects = {name: head_effects(t.stack(diffs)) for name, diffs in gemma_diffs.items()}
    
    
    def net_fall(rows: slice) -> float:
        lost = {}
        for name in ("bf16", "fp32 readout"):
            errors = sign_errors(gemma_effects["fp32"][rows], gemma_effects[name][rows])
            lost[name] = errors["zero"] + errors["flipped"]
        return 1 - lost["fp32 readout"] / lost["bf16"]
    
    
    q2 = net_fall(slice(None))
    q2_chunks = per_chunk(lambda lo, hi: net_fall(slice(lo, hi)))
    
    # Q3: fp16, bf16 and int8 against fp32
    model = AutoModelForCausalLM.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION, dtype=t.float16, device_map={"": device}).eval()
    _, fp16_logits = utils.run_gemma(model, set_a)
    del model
    utils.free_gpu()
    predictions = {"A": fp16_logits.argmax(-1), "B": ladder[16]["predictions"], "C": ladder[8]["predictions"]}
    del fp16_logits
    
    
    def agreement(letter_: str, lo: int, hi: int) -> float:
        return (predictions[letter_][lo:hi] == ref_predictions[lo:hi])[mask_a[lo:hi]].float().mean().item()
    
    
    q3 = {name: agreement(name, 0, 16) for name in "ABC"}
    q3_chunks = {name: per_chunk(lambda lo, hi: agreement(name, lo, hi)) for name in "ABC"}
    
    # Q4: the layer-7 SAE
    sae7 = utils.load_sae(7, device)
    ref_features7 = utils.sae_features(sae7, ref_states[7][mask_a])
    features7 = utils.sae_features(sae7, ladder[4]["states"][7][mask_a])
    per_window = mask_a.sum(1)[0].item()
    q4 = feature_agreement(ref_features7, features7, K)["overlap"]
    q4_chunks = per_chunk(lambda lo, hi: feature_agreement(ref_features7[lo * per_window : hi * per_window], features7[lo * per_window : hi * per_window], K)["overlap"])
    
    # Q5: fp32, one prompt alone and inside a batch of 8
    model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, 32, device)
    q5_runs = []
    for row in range(3):
        with t.no_grad():
            alone = model(input_ids=set_a[row : row + 1].to(device)).logits[0].float()
            in_batch = model(input_ids=set_a[:8].to(device)).logits[row].float()
        q5_runs.append((alone - in_batch).abs().max().item())
    del model
    utils.free_gpu()
    q5 = float(np.mean(q5_runs))
    
    print(f"Q1: KV cache, 8,192 tokens, batch 4: {q1:.3f} GB")
    gemma_lost = {name: gemma_effects[name].sign() != gemma_effects["fp32"].sign() for name in ("bf16", "fp32 readout")}
    recovered, newly_lost = int((gemma_lost["bf16"] & ~gemma_lost["fp32 readout"]).sum()), int((gemma_lost["fp32 readout"] & ~gemma_lost["bf16"]).sum())
    print(f"Q2: Gemma, net fall in lost effects with the fp32 readout: {q2:.3f}   thirds: {np.round(q2_chunks, 3).tolist()}")
    print(f"    lost {int(gemma_lost['bf16'].sum())} with the raw logits, {int(gemma_lost['fp32 readout'].sum())} with the fp32 readout: {recovered} recovered, {newly_lost} newly lost")
    for name in ("bf16", "fp32 readout"):
        errors = sign_errors(gemma_effects["fp32"], gemma_effects[name])
        print(f"    {name:18s} exactly 0 {errors['zero']:.3f}, wrong sign {errors['flipped']:.3f}, largest effect lost {errors['largest']:.3f}")
    spacing = 0.125  # of bf16 numbers between 16 and 32, where the larger of Gemma's logits lie
    above = gemma_effects["bf16"].abs() > spacing
    gemma_wrong = gemma_effects["bf16"].sign() * gemma_effects["fp32"].sign() < 0
    print(f"    the names' raw logits without a patch lie between {min(gemma_logits):.1f} and {max(gemma_logits):.1f}")
    print(f"    bf16 effects larger than the spacing ({spacing}): {int(above.sum())} of {above.numel()}, {int((above & gemma_wrong).sum())} of them with the wrong sign")
    print("    " + pd.DataFrame({name: floor_rule(gemma_effects["fp32"], gemma_effects[name]) for name in ("bf16", "fp32 readout")}).T.to_string().replace("\n", "\n    "))
    print("Q3: same next token as fp32, set A: " + ", ".join(f"{k} {v:.3f}" for k, v in q3.items()))
    for name in "ABC":
        print(f"    {name} on three thirds of the windows: {np.round(q3_chunks[name], 3).tolist()}")
    print(
        f"Q4: layer-7 overlap, 4-bit against fp32: {q4:.3f}   thirds: {np.round(q4_chunks, 3).tolist()}   "
        f"(layer 13: {ladder[4]['overlap']:.3f}; relative error at layer 13: {ladder[4]['error'][utils.LAYER]:.3f}, "
        f"at layer 7: {ladder[4]['error'][7]:.3f})"
    )
    print(f"Q5: fp32 alone against batch of 8, prompts 0 to 2: {[f'{x:.2g}' for x in q5_runs]}   mean {q5:.2g}")
    utils.plot_quiz_runs(
        {"Q1\nKV cache\n(GB)": q1, "Q2\nnet fall in\nlost effects": q2, "Q3 A\nfp16": q3["A"], "Q3 B\nbf16": q3["B"], "Q3 C\nint8": q3["C"], "Q4\nlayer 7\noverlap": q4},
        "The quiz runs (Q5 is a logit difference: see above)", "GB (Q1), or a share",
    )
    
    # the written key must still be what these runs produce
    assert letter(q1, [0.05, 0.15, 0.4, 1.0]) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2, [0.05, 0.4, 0.65, 0.9]) == quiz.questions["Q2"].key, "Q2 key has drifted"
    ranking = Ranking.from_values(q3, eps=0.04)
    assert ranking.grade(quiz.questions["Q3"].key_text)[0] == ranking.out_of, "Q3 key has drifted"
    for i in range(3):
        chunk_ranking = Ranking.from_values({name: q3_chunks[name][i] for name in "ABC"}, eps=0.04)
        assert chunk_ranking.grade(quiz.questions["Q3"].key_text)[0] == chunk_ranking.out_of, f"Q3 key is not stable on third {i}"
    assert letter(q4, [0.6, 0.7, 0.8, 0.9]) == quiz.questions["Q4"].key, "Q4 key has drifted"
    assert letter(q5, [1e-6, 1e-5, 1e-3, 0.1]) == quiz.questions["Q5"].key, "Q5 key has drifted"
    print("The written key matches these runs.")

# %%

if MAIN:
    import plotly.graph_objects as go
    from nnsight import LanguageModel
    from plotly.subplots import make_subplots
    
    dash_prompt = "The capital of France is Paris, and the capital of Japan is Tokyo. The Eiffel Tower is in"
    nn_model = LanguageModel(utils.MODEL_ID, revision=utils.MODEL_REVISION, device_map={"": device}, dtype=t.bfloat16, attn_implementation="eager")
    n_layers = len(nn_model.model.layers)
    residuals, attentions = [], []
    with nn_model.trace(dash_prompt):
        for layer in range(n_layers):  # modules must be read in the order the model runs them
            attentions.append(nn_model.model.layers[layer].self_attn.output.save())
            residuals.append(nn_model.model.layers[layer].output.save())
    norms = t.stack([r[0].detach().float().norm(dim=-1).cpu() for r in residuals])  # (layer, token)
    weights = t.stack([a[1][0].detach().float().cpu() for a in attentions])  # (layer, head, query, key)
    entropy = -(weights * (weights + 1e-12).log()).sum(-1)[..., 1:].mean(-1)  # (layer, head), averaged over queries after the first
    dash_tokens = [tokenizer.decode(i) for i in tokenizer(dash_prompt)["input_ids"]]
    
    fig = make_subplots(rows=1, cols=2, subplot_titles=("log10 residual-stream norm", "attention entropy (nats)"), column_widths=[0.65, 0.35])
    fig.add_trace(go.Heatmap(z=norms.log10().numpy(), x=dash_tokens, y=list(range(n_layers)), colorscale="Viridis", colorbar=dict(x=0.62, title="log10")), row=1, col=1)
    fig.add_trace(go.Heatmap(z=entropy.numpy(), x=[f"head {h}" for h in range(entropy.shape[1])], y=list(range(n_layers)), colorscale="Magma", colorbar=dict(title="nats")), row=1, col=2)
    fig.update_yaxes(title_text="layer", autorange="reversed")
    fig.update_layout(height=520, width=1000, title=f"Gemma 3 1B on {len(dash_tokens)} tokens: the residual stream and its attention heads")
    fig.show()
    print(f"residual norm at the first token (the beginning-of-sequence token): {norms[:, 0].mean():.0f}; at the other tokens: {norms[:, 1:].mean():.0f}")
    print(f"attention entropy: lowest {entropy.min():.2f}, highest {entropy.max():.2f} (a head spread evenly over all {len(dash_tokens)} tokens would have {np.log(len(dash_tokens)):.2f})")
    del nn_model, residuals, attentions
    utils.free_gpu()

# %%

total_27b = count_parameters(utils.GEMMA_3_27B)["total"]
rows = []
for bits, compute_bytes in [(16, 2), (8, 2), (4, 2)]:
    budget = estimate_inference_memory(utils.GEMMA_3_27B, 8192, 1, bits, compute_bytes, mask_bytes=4)
    rows.append({"precision": utils.PRECISION_NAMES[bits], **{k: round(v, 1) for k, v in budget.items()}, "fits in 24 GB": budget["total"] <= 24})
print(f"Gemma 3 27B text model: {total_27b / 1e9:.1f} billion parameters")
display(pd.DataFrame(rows).set_index("precision"))

# %%
